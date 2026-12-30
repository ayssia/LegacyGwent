using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Threading;
using Cynthia.Card.AI;

namespace Cynthia.Card.Server
{
    public partial class GwentServerGame
    {
        private bool _atSearchDecision;
        private bool _canResumeSearchTurn;

        private GwentServerGame(GwentCardDataService cardService)
        {
            _gwentCardTypeService = cardService;
            dailyMatchId = string.Empty;
            GameResultEvent = _ => { };
        }

        /// <summary>Immediately abort a forked search simulation once leaf depth is reached.</summary>
        public void StopSearchSimulation()
        {
            Interlocked.Exchange(ref _settlementStarted, 1);
            _setGameEnd.TrySetResult(-1);
        }

        /// <summary>
        /// Capture a clean search snapshot right at GetDragOrPass.
        /// Works for BOTH headless AI-vs-AI AND live ClientPlayer-vs-AI matches (never copies transport/viewers/rewards).
        /// </summary>
        public SearchSnapshot CaptureSearchSnapshot()
        {
            if (!_atSearchDecision || IsSettled)
                throw new NotSupportedException("A search snapshot requires an active unsettled GetDragOrPass decision.");

            var template = new GwentServerGame(_gwentCardTypeService);
            CopySearchWorld(this, template);
            return new SearchSnapshot(template);
        }

        public sealed class SearchSnapshot
        {
            private readonly GwentServerGame _world;

            internal SearchSnapshot(GwentServerGame world)
            {
                _world = world;
            }

            public int ActiveSeat => _world.GameRound.ToPlayerIndex(_world);
            public int SmallRound => _world.CurrentRoundCount + 1;
            public Faction GetFaction(int seat) => _world.PlayersFaction[seat];
            public int GetHandCount(int seat) => _world.PlayersHandCard[seat].Count;
            public int GetPoints(int seat) =>
                _world.PlayersPlace[seat][0].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus) +
                _world.PlayersPlace[seat][1].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus) +
                _world.PlayersPlace[seat][2].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus);
            public bool IsPassed(int seat) => _world.IsPlayersPass[seat];
            public IReadOnlyList<PublicTurnEvent> GetPublicHistory() =>
                _world.PublicHistory as IReadOnlyList<PublicTurnEvent> ?? _world.PublicHistory.ToList();
            public IReadOnlyList<PublicTurnEvent> GetPublicHistoryV5() =>
                _world.PublicHistoryV5 as IReadOnlyList<PublicTurnEvent> ?? _world.PublicHistoryV5.ToList();

            /// <summary>
            /// Create an isolated exact mid-game fork (preserving true hands/decks with a fresh RNG seed)
            /// strictly for offline RL hard-state / endgame self-play training (NEVER used in fair search!).
            /// When shuffleDecks is true, both players' unordered remaining decks are shuffled with rng so
            /// repeated R1/R2 forks explore diverse future draw sequences while preserving immediate state parity.
            /// </summary>
            public GwentServerGame ForkExact(AIPlayer player0, AIPlayer player1, Random rng, bool shuffleDecks = false)
            {
                var fork = new GwentServerGame(_world._gwentCardTypeService)
                {
                    RNG = rng,
                    _canResumeSearchTurn = true,
                    Players = new Player[] { player0, player1 },
                };
                CopySearchWorld(_world, fork);
                if (shuffleDecks && rng != null)
                {
                    for (int seat = 0; seat < 2; seat++)
                    {
                        var deck = fork.PlayersDeck[seat];
                        for (int i = deck.Count - 1; i > 0; i--)
                        {
                            int j = rng.Next(i + 1);
                            (deck[i], deck[j]) = (deck[j], deck[i]);
                        }
                    }
                }
                player0.Data = BuildClientGameData(fork, 0);
                player1.Data = BuildClientGameData(fork, 1);
                return fork;
            }

            /// <summary>
            /// Create an isolated, strictly FAIR determinized fork for lookahead search:
            /// 1) Shuffles mySeat's deck with private RNG (never peeks at real draw order).
            /// 2) Replaces all unrevealed enemy hand cards AND all enemy deck cards with fair sampled cards
            ///    derived solely from public information (enemy faction + seen cards + optional public archetype templates).
            /// 3) Rebuilds both forked AIPlayers' ClientGameData cleanly from the determinized world.
            /// </summary>
            public GwentServerGame ForkFair(
                AIPlayer player0,
                AIPlayer player1,
                int mySeat,
                Random rng,
                IReadOnlyList<IReadOnlyList<string>> publicArchetypes = null,
                IReadOnlyDictionary<string, float> enemyHandBelief = null,
                IReadOnlyDictionary<string, float> enemyDeckBelief = null,
                float beliefOddsDivisor = 1.0f)
            {
                var fork = new GwentServerGame(_world._gwentCardTypeService)
                {
                    RNG = rng,
                    _canResumeSearchTurn = true,
                    Players = new Player[] { player0, player1 },
                };
                CopySearchWorld(_world, fork);

                int enemySeat = 1 - mySeat;
                ScrubAndDeterminizeFairly(fork, mySeat, enemySeat, rng, publicArchetypes, enemyHandBelief, enemyDeckBelief, beliefOddsDivisor);

                // Rebuild fresh fair ClientGameData for both seats directly from fork state
                player0.Data = BuildClientGameData(fork, 0);
                player1.Data = BuildClientGameData(fork, 1);
                return fork;
            }

            /// <summary>
            /// Experimental benchmark-only fork where mySeat's search sees enemySeat's TRUE current hand,
            /// while still shuffling mySeat's deck and fairly determinizing enemySeat's remaining deck and concealed ambushes.
            /// Never mutates CardStatus.IsReveal so Reveal-archetype card rules remain 100% faithful.
            /// </summary>
            public GwentServerGame ForkPeekEnemyHand(
                AIPlayer player0,
                AIPlayer player1,
                int mySeat,
                Random rng,
                IReadOnlyList<IReadOnlyList<string>> publicArchetypes = null,
                IReadOnlyDictionary<string, float> enemyDeckBelief = null,
                float beliefOddsDivisor = 1.0f)
            {
                var fork = new GwentServerGame(_world._gwentCardTypeService)
                {
                    RNG = rng,
                    _canResumeSearchTurn = true,
                    Players = new Player[] { player0, player1 },
                };
                CopySearchWorld(_world, fork);

                int enemySeat = 1 - mySeat;
                ScrubAndDeterminizeFairly(
                    fork, mySeat, enemySeat, rng, publicArchetypes,
                    enemyHandBelief: null, enemyDeckBelief: enemyDeckBelief,
                    beliefOddsDivisor: beliefOddsDivisor, keepTrueEnemyHand: true);

                player0.Data = BuildClientGameData(fork, 0);
                player1.Data = BuildClientGameData(fork, 1);
                return fork;
            }

            private static void ScrubAndDeterminizeFairly(
                GwentServerGame fork,
                int mySeat,
                int enemySeat,
                Random rng,
                IReadOnlyList<IReadOnlyList<string>> publicArchetypes,
                IReadOnlyDictionary<string, float> enemyHandBelief,
                IReadOnlyDictionary<string, float> enemyDeckBelief,
                float beliefOddsDivisor,
                bool keepTrueEnemyHand = false)
            {
                // 1. Shuffle my own remaining deck so search never peeks at true future draw order
                ShuffleInPlace(fork.PlayersDeck[mySeat], rng);

                // 2. Collect ONLY publicly visible cards belonging to enemy (board non-concealed, cemetery, revealed hand, leader)
                var enemyFaction = fork.PlayersFaction[enemySeat];
                var seenEnemyIds = new List<string>(32);
                string enemyLeaderId = fork.PlayersLeader[enemySeat].Count > 0
                    ? fork.PlayersLeader[enemySeat][0].Status.CardId
                    : fork.PlayerBaseDeck[enemySeat]?.Leader.CardId;
                if (!string.IsNullOrEmpty(enemyLeaderId)) seenEnemyIds.Add(enemyLeaderId);
                for (int r = 0; r < 3; r++)
                    foreach (var c in fork.PlayersPlace[enemySeat][r])
                        if (!c.Status.Conceal && !string.IsNullOrEmpty(c.Status.CardId))
                            seenEnemyIds.Add(c.Status.CardId);
                foreach (var c in fork.PlayersCemetery[enemySeat])
                    if (!string.IsNullOrEmpty(c.Status.CardId) && c.Status.CardId != CardId.LandOfAThousandFables)
                        seenEnemyIds.Add(c.Status.CardId);
                for (int r = 0; r < 3; r++)
                    foreach (var c in fork.PlayersPlace[mySeat][r])
                        if (!c.Status.Conceal && c.Status.IsSpying && !string.IsNullOrEmpty(c.Status.CardId) && c.Status.CardId != CardId.LandOfAThousandFables)
                            seenEnemyIds.Add(c.Status.CardId);
                foreach (var c in fork.PlayersHandCard[enemySeat])
                    if ((keepTrueEnemyHand || c.Status.IsReveal) && !string.IsNullOrEmpty(c.Status.CardId))
                        seenEnemyIds.Add(c.Status.CardId);

                int unrevealedHandCount = 0;
                if (!keepTrueEnemyHand)
                {
                    foreach (var c in fork.PlayersHandCard[enemySeat])
                        if (!c.Status.IsReveal) unrevealedHandCount++;
                }
                int enemyDeckCount = fork.PlayersDeck[enemySeat].Count;
                int totalNeeded = unrevealedHandCount + enemyDeckCount;

                // 3. Sample plausible fair enemy cards from public info (never reads real hidden enemy hand/deck!)
                var (sampledHandIds, sampledDeckIds) = (enemyHandBelief != null || enemyDeckBelief != null)
                    ? SampleFairEnemyCardsWithBelief(enemyFaction, seenEnemyIds, unrevealedHandCount, enemyDeckCount, rng, enemyHandBelief, enemyDeckBelief, beliefOddsDivisor)
                    : SplitSampled(SampleFairEnemyCards(enemyFaction, enemyLeaderId, seenEnemyIds, totalNeeded, rng, publicArchetypes), unrevealedHandCount, enemyDeckCount);

                // 4. Replace unrevealed enemy hand cards in-place (preserving revealed cards at their exact positions)
                if (!keepTrueEnemyHand)
                {
                    int hCursor = 0;
                    var enemyHand = fork.PlayersHandCard[enemySeat];
                    for (int i = 0; i < enemyHand.Count; i++)
                    {
                        if (enemyHand[i].Status.IsReveal) continue;
                        string cid = sampledHandIds[hCursor++];
                        var status = new CardStatus(cid, enemyFaction, RowPosition.MyHand);
                        enemyHand[i] = new GameCard(fork, enemySeat, status, cid);
                    }
                }

                // 5. Replace entire enemy deck with remaining fair sampled cards
                var enemyDeck = fork.PlayersDeck[enemySeat];
                enemyDeck.Clear();
                for (int i = 0; i < enemyDeckCount; i++)
                {
                    string cid = sampledDeckIds[i];
                    var status = new CardStatus(cid, enemyFaction, RowPosition.MyDeck);
                    enemyDeck.Add(new GameCard(fork, enemySeat, status, cid));
                }

                // 6. Fairly determinize any face-down concealed enemy board cards (e.g. Scoia'tael Ambush)
                var ambushPool = GetAmbushPool();
                if (ambushPool.Count > 0)
                {
                    var seenCounts = new Dictionary<string, int>(StringComparer.Ordinal);
                    foreach (var sid in seenEnemyIds)
                        seenCounts[sid] = seenCounts.TryGetValue(sid, out var sc) ? sc + 1 : 1;

                    var concealedMap = new Dictionary<GameCard, GameCard>(ReferenceEqualityComparer.Instance);
                    for (int r = 0; r < 3; r++)
                    {
                        var row = fork.PlayersPlace[enemySeat][r];
                        var rowPos = r == 0 ? RowPosition.MyRow1 : (r == 1 ? RowPosition.MyRow2 : RowPosition.MyRow3);
                        for (int i = 0; i < row.Count; i++)
                        {
                            if (!row[i].Status.Conceal) continue;
                            var avail = ambushPool.Where(id =>
                            {
                                if (!GwentMap.CardMap.TryGetValue(id, out var info)) return false;
                                int maxCopies = info.Group == Group.Copper ? 3 : 1;
                                int cur = seenCounts.TryGetValue(id, out var cc) ? cc : 0;
                                return cur < maxCopies;
                            }).ToList();
                            if (avail.Count == 0) avail = ambushPool;
                            string cid = avail[rng.Next(avail.Count)];
                            seenCounts[cid] = seenCounts.TryGetValue(cid, out var ac) ? ac + 1 : 1;
                            // Keep IsCardBack = false on server-side CardStatus (matches live PlanceConceal so owner & post-flip see identity).
                            var status = new CardStatus(cid, enemyFaction, rowPos)
                            {
                                Conceal = true,
                            };
                            if (cid == CardId.Malena || cid == CardId.VriheddSappers)
                            {
                                status.IsCountdown = true;
                                status.Countdown = 2;
                            }
                            var fakeAmbush = new GameCard(fork, enemySeat, status, cid);
                            concealedMap[row[i]] = fakeAmbush;
                            row[i] = fakeAmbush;
                        }
                    }
                    if (concealedMap.Count > 0)
                    {
                        for (int i = 0; i < fork.HistoryList.Count; i++)
                        {
                            var h = fork.HistoryList[i];
                            if (h.PlayerIndex == enemySeat && h.CardId != null && concealedMap.TryGetValue(h.CardId, out var repl))
                                fork.HistoryList[i] = (h.PlayerIndex, repl);
                        }
                    }
                }

                // 7. Scrub enemy PlayerBaseDeck so no card effect or settlement can ever observe hidden deck contents
                if (fork.PlayerBaseDeck[enemySeat] != null)
                {
                    var fairBase = new List<GwentCard>();
                    foreach (var cid in seenEnemyIds)
                        if (GwentMap.CardMap.TryGetValue(cid, out var info) && info.Group != Group.Leader)
                            fairBase.Add(info);
                    foreach (var cid in sampledHandIds)
                        if (GwentMap.CardMap.TryGetValue(cid, out var info) && info.Group != Group.Leader)
                            fairBase.Add(info);
                    foreach (var cid in sampledDeckIds)
                        if (GwentMap.CardMap.TryGetValue(cid, out var info) && info.Group != Group.Leader)
                            fairBase.Add(info);
                    fork.PlayerBaseDeck[enemySeat].Deck = fairBase;
                }
            }

            private static List<string> _ambushPoolCache;
            private static List<string> GetAmbushPool()
            {
                if (_ambushPoolCache != null) return _ambushPoolCache;
                var list = GwentMap.CardMap.Values
                    .Where(c => c.IsConcealCard && c.Group != Group.Leader)
                    .Select(c => c.CardId)
                    .OrderBy(id => id, StringComparer.Ordinal)
                    .ToList();
                _ambushPoolCache = list;
                return list;
            }

            private static readonly ConcurrentDictionary<Faction, (List<string> Golds, List<string> Silvers, List<string> Coppers)> PoolCache = new();
            private static readonly ConcurrentDictionary<Faction, (List<string> Golds, List<string> Silvers, List<string> Coppers)> DistinctPoolCache = new();

            private static (List<string> Golds, List<string> Silvers, List<string> Coppers) GetFactionPoolDistinct(Faction fac)
            {
                return DistinctPoolCache.GetOrAdd(fac, f =>
                {
                    var (g, s, c) = GetFactionPool(f);
                    return (
                        g.Distinct(StringComparer.Ordinal).ToList(),
                        s.Distinct(StringComparer.Ordinal).ToList(),
                        c.Distinct(StringComparer.Ordinal).ToList());
                });
            }

            private static (List<string> Golds, List<string> Silvers, List<string> Coppers) GetFactionPool(Faction fac)
            {
                return PoolCache.GetOrAdd(fac, f =>
                {
                    var all = GwentMap.CardMap.Values
                        .Where(c => DiyAiCardPool.IsUserDeckCard(c.CardId) &&
                                    (c.Faction == f || c.Faction == Faction.Neutral) &&
                                    c.Group != Group.Leader)
                        .OrderBy(c => c.CardId, StringComparer.Ordinal)
                        .ToList();
                    // Weight faction cards slightly more heavily by repeating them once
                    var g = new List<string>();
                    var s = new List<string>();
                    var cp = new List<string>();
                    foreach (var c in all)
                    {
                        int reps = c.Faction == f ? 3 : 1;
                        var dst = c.Group == Group.Gold ? g : (c.Group == Group.Silver ? s : cp);
                        for (int k = 0; k < reps; k++) dst.Add(c.CardId);
                    }
                    return (g, s, cp);
                });
            }

            private static List<string> SampleFairEnemyCards(
                Faction fac,
                string enemyLeaderId,
                List<string> seenEnemyIds,
                int totalNeeded,
                Random rng,
                IReadOnlyList<IReadOnlyList<string>> publicArchetypes)
            {
                var result = new List<string>(totalNeeded);
                if (totalNeeded <= 0) return result;

                // Count seen golds/silvers/copies so we respect standard Gwent deck limits
                var seenCounts = new Dictionary<string, int>(StringComparer.Ordinal);
                int seenGolds = 0, seenSilvers = 0;
                foreach (var cid in seenEnemyIds)
                {
                    seenCounts.TryGetValue(cid, out int cur);
                    seenCounts[cid] = cur + 1;
                    if (GwentMap.CardMap.TryGetValue(cid, out var info))
                    {
                        if (info.Group == Group.Gold) seenGolds++;
                        else if (info.Group == Group.Silver) seenSilvers++;
                    }
                }

                // Optional public archetype belief matching (strictly from leader + seen cards!)
                if (publicArchetypes != null && publicArchetypes.Count > 0)
                {
                    var candidates = new List<(IReadOnlyList<string> Deck, double Weight)>();
                    foreach (var arch in publicArchetypes)
                    {
                        if (arch == null || arch.Count < 2) continue;
                        // arch[0] is Leader, arch[1..] are deck cards
                        if (!GwentMap.CardMap.TryGetValue(arch[0], out var lInfo) || lInfo.Faction != fac) continue;
                        int overlap = 0;
                        var archSet = new HashSet<string>(arch, StringComparer.Ordinal);
                        foreach (var sid in seenEnemyIds)
                            if (archSet.Contains(sid)) overlap++;
                        double w = (arch[0] == enemyLeaderId ? 3.0 : 0.5) * Math.Pow(1.8, overlap);
                        candidates.Add((arch, w));
                    }
                    if (candidates.Count > 0 && rng.NextDouble() < 0.70)
                    {
                        double sumW = candidates.Sum(x => x.Weight);
                        double u = rng.NextDouble() * sumW;
                        double acc = 0;
                        IReadOnlyList<string> chosen = candidates[^1].Deck;
                        foreach (var c in candidates) { acc += c.Weight; if (u <= acc) { chosen = c.Deck; break; } }

                        // Subtract seen cards from chosen archetype template
                        var remCounts = new Dictionary<string, int>(StringComparer.Ordinal);
                        for (int i = 1; i < chosen.Count; i++)
                        {
                            remCounts.TryGetValue(chosen[i], out int v);
                            remCounts[chosen[i]] = v + 1;
                        }
                        foreach (var kv in seenCounts)
                        {
                            if (remCounts.TryGetValue(kv.Key, out int v))
                                remCounts[kv.Key] = Math.Max(0, v - kv.Value);
                        }
                        var remList = new List<string>();
                        foreach (var kv in remCounts)
                            for (int k = 0; k < kv.Value; k++) remList.Add(kv.Key);
                        ShuffleInPlace(remList, rng);
                        for (int i = 0; i < remList.Count && result.Count < totalNeeded; i++)
                            result.Add(remList[i]);
                    }
                }

                // Fill any remaining slots cleanly from fair faction + neutral pool respecting Gwent deck rules
                var (golds, silvers, coppers) = GetFactionPool(fac);
                int needGolds = Math.Max(0, 4 - seenGolds);
                int needSilvers = Math.Max(0, 6 - seenSilvers);
                var used = new Dictionary<string, int>(seenCounts, StringComparer.Ordinal);

                // Proportionally allocate remaining golds & silvers
                int guard = 0;
                while (result.Count < totalNeeded && guard++ < 400)
                {
                    int remSlots = totalNeeded - result.Count;
                    double pGold = Math.Min(0.4, needGolds / Math.Max(1.0, remSlots));
                    double pSilver = Math.Min(0.4, needSilvers / Math.Max(1.0, remSlots));
                    double u = rng.NextDouble();
                    string cid;
                    int limit;
                    if (u < pGold && needGolds > 0 && golds.Count > 0)
                    {
                        cid = golds[rng.Next(golds.Count)];
                        limit = 1;
                    }
                    else if (u < pGold + pSilver && needSilvers > 0 && silvers.Count > 0)
                    {
                        cid = silvers[rng.Next(silvers.Count)];
                        limit = 1;
                    }
                    else
                    {
                        cid = coppers[rng.Next(coppers.Count)];
                        limit = 3;
                    }

                    used.TryGetValue(cid, out int cur);
                    if (cur >= limit) continue;
                    used[cid] = cur + 1;
                    result.Add(cid);
                    if (GwentMap.CardMap.TryGetValue(cid, out var info))
                    {
                        if (info.Group == Group.Gold) needGolds = Math.Max(0, needGolds - 1);
                        else if (info.Group == Group.Silver) needSilvers = Math.Max(0, needSilvers - 1);
                    }
                }
                while (result.Count < totalNeeded)
                    result.Add(coppers[rng.Next(coppers.Count)]);

                ShuffleInPlace(result, rng);
                return result;
            }

            private static (List<string> Hand, List<string> Deck) SplitSampled(List<string> all, int handCount, int deckCount)
            {
                var h = new List<string>(handCount);
                var d = new List<string>(deckCount);
                for (int i = 0; i < handCount && i < all.Count; i++) h.Add(all[i]);
                for (int i = handCount; i < handCount + deckCount && i < all.Count; i++) d.Add(all[i]);
                return (h, d);
            }

            /// <summary>
            /// Strictly fair belief-guided determinization: samples unrevealed enemy hand and deck from the
            /// neural belief head P(c in EnemyHand | public) and P(c in EnemyDeck | public), strictly obeying
            /// Gwent deck-construction limits (<=4 Gold, <=6 Silver, <=1 unique Gold/Silver, <=3 Copper) after
            /// subtracting all publicly seen enemy cards.
            /// </summary>
            private static (List<string> Hand, List<string> Deck) SampleFairEnemyCardsWithBelief(
                Faction fac,
                List<string> seenEnemyIds,
                int handNeeded,
                int deckNeeded,
                Random rng,
                IReadOnlyDictionary<string, float> handBelief,
                IReadOnlyDictionary<string, float> deckBelief,
                float beliefOddsDivisor = 1.0f)
            {
                var seenCounts = new Dictionary<string, int>(StringComparer.Ordinal);
                int seenGolds = 0, seenSilvers = 0;
                foreach (var cid in seenEnemyIds)
                {
                    seenCounts.TryGetValue(cid, out int cur);
                    seenCounts[cid] = cur + 1;
                    if (GwentMap.CardMap.TryGetValue(cid, out var info))
                    {
                        if (info.Group == Group.Gold) seenGolds++;
                        else if (info.Group == Group.Silver) seenSilvers++;
                    }
                }

                // Cached deduplicated pool (GetFactionPool repeats faction cards 3x for uniform mode; belief already encodes faction priors!)
                var (golds, silvers, coppers) = GetFactionPoolDistinct(fac);
                int remGolds = Math.Max(0, 4 - seenGolds);
                int remSilvers = Math.Max(0, 6 - seenSilvers);
                var used = new Dictionary<string, int>(seenCounts, StringComparer.Ordinal);
                int totalRemSlots = Math.Max(1, handNeeded + deckNeeded);

                string PickWeightedFromGroup(List<string> pool, int limit, IReadOnlyDictionary<string, float> belief)
                {
                    int availCount = 0;
                    double calSum = 0.0;
                    var ws = new double[pool.Count];
                    for (int i = 0; i < pool.Count; i++)
                    {
                        string id = pool[i];
                        used.TryGetValue(id, out int cur);
                        if (cur >= limit) { ws[i] = -1.0; continue; }
                        availCount++;
                        double rawP = (belief != null && belief.TryGetValue(id, out float bp)) ? Math.Clamp(bp, 1e-5, 0.9999) : 0.01;
                        // Undo pos_weight odds shift EXACTLY ONCE when uncalibrated (divisor > 1), else keep calibrated p directly
                        double calP = beliefOddsDivisor > 1.001f
                            ? rawP / (rawP + beliefOddsDivisor * (1.0 - rawP))
                            : rawP;
                        ws[i] = calP;
                        calSum += calP;
                    }
                    if (availCount <= 0) return null;
                    // Scale-invariant Dirichlet blend replacing fixed +0.012 uniform floor
                    const double lambda = 0.15;
                    double uniformP = 1.0 / availCount;
                    double sumW = 0.0;
                    for (int i = 0; i < pool.Count; i++)
                    {
                        if (ws[i] < 0.0) { ws[i] = 0.0; continue; }
                        double normCalP = calSum > 1e-9 ? (ws[i] / calSum) : uniformP;
                        double w = (1.0 - lambda) * normCalP + lambda * uniformP;
                        ws[i] = w;
                        sumW += w;
                    }
                    if (sumW <= 1e-12) return null;
                    double u = rng.NextDouble() * sumW;
                    double acc = 0.0;
                    for (int i = 0; i < pool.Count; i++)
                    {
                        if (ws[i] <= 0.0) continue;
                        acc += ws[i];
                        if (u <= acc) return pool[i];
                    }
                    for (int i = pool.Count - 1; i >= 0; i--)
                        if (ws[i] > 0.0) return pool[i];
                    return null;
                }

                List<string> SampleZone(int count, IReadOnlyDictionary<string, float> belief)
                {
                    var picked = new List<string>(count);
                    if (count <= 0) return picked;

                    for (int k = 0; k < count; k++)
                    {
                        double pGold = Math.Min(0.42, remGolds / Math.Max(1.0, (double)totalRemSlots));
                        double pSilver = Math.Min(0.42, remSilvers / Math.Max(1.0, (double)totalRemSlots));
                        double u = rng.NextDouble();
                        string chosenId = null;
                        Group chosenGrp = Group.Copper;

                        if (u < pGold && remGolds > 0 && golds.Count > 0)
                        {
                            chosenId = PickWeightedFromGroup(golds, 1, belief);
                            chosenGrp = Group.Gold;
                        }
                        else if (u < pGold + pSilver && remSilvers > 0 && silvers.Count > 0)
                        {
                            chosenId = PickWeightedFromGroup(silvers, 1, belief);
                            chosenGrp = Group.Silver;
                        }
                        if (chosenId == null)
                        {
                            chosenId = PickWeightedFromGroup(coppers, 3, belief) ?? coppers[rng.Next(coppers.Count)];
                            chosenGrp = Group.Copper;
                        }

                        picked.Add(chosenId);
                        used.TryGetValue(chosenId, out int cCur);
                        used[chosenId] = cCur + 1;
                        if (chosenGrp == Group.Gold) remGolds = Math.Max(0, remGolds - 1);
                        else if (chosenGrp == Group.Silver) remSilvers = Math.Max(0, remSilvers - 1);
                        totalRemSlots = Math.Max(1, totalRemSlots - 1);
                    }
                    ShuffleInPlace(picked, rng);
                    return picked;
                }

                // Sample enemy hand first (highest tactical leverage), then remaining deck
                var hand = SampleZone(handNeeded, handBelief ?? deckBelief);
                var deck = SampleZone(deckNeeded, deckBelief ?? handBelief);
                return (hand, deck);
            }

            private static CardStatus CloneStatus(CardStatus s)
            {
                if (s == null) return null;
                if (s.IsCardBack || string.IsNullOrEmpty(s.CardId) || !GwentMap.CardMap.ContainsKey(s.CardId))
                {
                    return new CardStatus(s.DeckFaction)
                    {
                        CardRow = s.CardRow,
                        Conceal = s.Conceal,
                        IsCardBack = s.IsCardBack,
                        IsReveal = s.IsReveal,
                    };
                }
                var c = new CardStatus(s.CardId) { CardRow = s.CardRow };
                c.CopyCurrentStateFrom(s);
                return c;
            }

            private static ClientGameData BuildClientGameData(GwentServerGame g, int mySeat)
            {
                int enSeat = 1 - mySeat;
                var d = new ClientGameData
                {
                    MyRow1Point = g.PlayersPlace[mySeat][0].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus),
                    MyRow2Point = g.PlayersPlace[mySeat][1].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus),
                    MyRow3Point = g.PlayersPlace[mySeat][2].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus),
                    EnemyRow1Point = g.PlayersPlace[enSeat][0].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus),
                    EnemyRow2Point = g.PlayersPlace[enSeat][1].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus),
                    EnemyRow3Point = g.PlayersPlace[enSeat][2].Where(x => !x.Status.Conceal).Sum(x => x.Status.Strength + x.Status.HealthStatus),
                    IsMyPlayerPass = g.IsPlayersPass[mySeat],
                    IsEnemyPlayerPass = g.IsPlayersPass[enSeat],
                    MyWinCount = g.PlayersWinCount[mySeat],
                    EnemyWinCount = g.PlayersWinCount[enSeat],
                    IsMyLeader = g.IsPlayersLeader[mySeat],
                    IsEnemyLeader = g.IsPlayersLeader[enSeat],
                    MyLeader = g.PlayersLeader[mySeat].Select(x => CloneStatus(x.Status)).ToList(),
                    EnemyLeader = g.PlayersLeader[enSeat].Select(x => CloneStatus(x.Status)).ToList(),
                    MyDeckCount = g.PlayersDeck[mySeat].Count,
                    EnemyDeckCount = g.PlayersDeck[enSeat].Count,
                    MyHandCount = g.PlayersHandCard[mySeat].Count + (g.IsPlayersLeader[mySeat] ? 1 : 0),
                    EnemyHandCount = g.PlayersHandCard[enSeat].Count + (g.IsPlayersLeader[enSeat] ? 1 : 0),
                    MyCemeteryCount = g.PlayersCemetery[mySeat].Count,
                    EnemyCemeteryCount = g.PlayersCemetery[enSeat].Count,
                    MyHandCard = g.PlayersHandCard[mySeat].Select(x => CloneStatus(x.Status)).ToList(),
                    EnemyHandCard = g.PlayersHandCard[enSeat].Select(x => x.Status.IsReveal ? CloneStatus(x.Status) : new CardStatus(g.PlayersFaction[enSeat])).ToList(),
                    MyCemetery = g.PlayersCemetery[mySeat].Select(x => CloneStatus(x.Status)).ToList(),
                    EnemyCemetery = g.PlayersCemetery[enSeat].Select(x => CloneStatus(x.Status)).ToList(),
                    MyStay = g.PlayersStay[mySeat].Select(x => CloneStatus(x.Status)).ToList(),
                    EnemyStay = g.PlayersStay[enSeat].Select(x => CloneStatus(x.Status)).ToList(),
                    MyDeck = g.PlayersDeck[mySeat].Select(x => CloneStatus(x.Status))
                        .OrderBy(x => x.CardId).OrderByDescending(x => x.Group).ThenByDescending(x => x.Strength).ToList(),
                    IsMyTurn = g.GameRound.ToPlayerIndex(g) == mySeat,
                };
                for (int r = 0; r < 3; r++)
                {
                    d.MyPlace[r] = g.PlayersPlace[mySeat][r].Select(x => CloneStatus(x.Status)).ToList();
                    d.EnemyPlace[r] = g.PlayersPlace[enSeat][r].Select(x => x.Status.Conceal ? new CardStatus(g.PlayersFaction[enSeat]) : CloneStatus(x.Status)).ToList();
                    d.MyRowStatus[r] = g.GameRowEffect[mySeat][r].RowStatus;
                    d.EnemyRowStatus[r] = g.GameRowEffect[enSeat][r].RowStatus;
                }
                return d;
            }

            private static void ShuffleInPlace<T>(IList<T> list, Random rng)
            {
                for (int i = list.Count - 1; i > 0; i--)
                {
                    int j = rng.Next(i + 1);
                    (list[i], list[j]) = (list[j], list[i]);
                }
            }
        }

        private static SearchGraph CopySearchWorld(GwentServerGame source, GwentServerGame target)
        {
            var graph = new SearchGraph(source, target);
            target._randomSeed = source._randomSeed;
            target.RowMaxCount = source.RowMaxCount;
            target.RedCoin = graph.Copy(source.RedCoin);
            target.balancePoint = source.balancePoint;
            target.BalancePoint = source.BalancePoint;
            target.CoinBidCompleted = source.CoinBidCompleted;
            target.IsCoinPubliclyRevealed = source.IsCoinPubliclyRevealed;
            target.isSpecialGame = source.isSpecialGame;
            target.GameRound = source.GameRound;
            target.RoundCount = source.RoundCount;
            target.CurrentRoundCount = source.CurrentRoundCount;
            target.TurnCardPlayedNum = source.TurnCardPlayedNum;
            target.PlayerBaseDeck = graph.Copy(source.PlayerBaseDeck);
            target.IsPlayersLeader = graph.Copy(source.IsPlayersLeader);
            target.PlayersWinCount = graph.Copy(source.PlayersWinCount);
            target.PlayersRoundResult = graph.Copy(source.PlayersRoundResult);
            target.PlayersFaction = graph.Copy(source.PlayersFaction);
            target.IsPlayersPass = graph.Copy(source.IsPlayersPass);
            target.IsPlayersMulligan = graph.Copy(source.IsPlayersMulligan);
            target.PlayersLeader = graph.Copy(source.PlayersLeader);
            target.PlayersDeck = graph.Copy(source.PlayersDeck);
            target.PlayersHandCard = graph.Copy(source.PlayersHandCard);
            target.PlayersPlace = graph.Copy(source.PlayersPlace);
            target.PlayersCemetery = graph.Copy(source.PlayersCemetery);
            target.PlayersStay = graph.Copy(source.PlayersStay);
            target.HistoryList = graph.Copy(source.HistoryList);
            target.PublicHistory = new List<PublicTurnEvent>(source.PublicHistory);
            target.PublicHistoryV5 = new List<PublicTurnEvent>(source.PublicHistoryV5);
            target._publicEventSeq = source._publicEventSeq;
            target._publicEventSeqV5 = source._publicEventSeqV5;
            target._publicTurnInRound = source._publicTurnInRound;
            target._inBigRoundEndCleanup = false;
            target._currentRootPlayCard = null;
            target.PostMulliganHandP0 = (int[])source.PostMulliganHandP0.Clone();
            target.PostMulliganHandP1 = (int[])source.PostMulliganHandP1.Clone();
            target.VoluntaryPlayOrPassTurns = new int[3][]
            {
                (int[])source.VoluntaryPlayOrPassTurns[0].Clone(),
                (int[])source.VoluntaryPlayOrPassTurns[1].Clone(),
                (int[])source.VoluntaryPlayOrPassTurns[2].Clone(),
            };
            target.VoluntaryPassedInRound = new bool[3][]
            {
                (bool[])source.VoluntaryPassedInRound[0].Clone(),
                (bool[])source.VoluntaryPassedInRound[1].Clone(),
                (bool[])source.VoluntaryPassedInRound[2].Clone(),
            };
            target.GameRowEffect = graph.Copy(source.GameRowEffect);
            target.LastRevealedTarget = graph.Copy(source.LastRevealedTarget);
            return graph;
        }

        private sealed class SearchGraph
        {
            private static readonly Func<object, object> ShallowCopy = typeof(object)
                .GetMethod("MemberwiseClone", BindingFlags.Instance | BindingFlags.NonPublic)
                .CreateDelegate<Func<object, object>>();
            private static readonly MethodInfo CloneMethod = typeof(SearchGraph)
                .GetMethod(nameof(Clone), BindingFlags.Instance | BindingFlags.NonPublic);
            private static readonly ConcurrentDictionary<Type, Action<object, object, SearchGraph>> CompiledCopiers = new();
            private readonly Dictionary<object, object> _copies = new(512, ReferenceEqualityComparer.Instance);

            public SearchGraph(GwentServerGame source, GwentServerGame target) => _copies.Add(source, target);

            public T Copy<T>(T value) => (T)Clone(value);

            private object Clone(object value)
            {
                if (value == null) return null;
                var type = value.GetType();
                if (IsScalar(type)) return value;
                if (_copies.TryGetValue(value, out var existing)) return existing;

                // GwentCard entries live in static GwentMap.CardMap and are read-only metadata; never mutate them.
                if (value is GwentCard definition) return definition;
                if (value is ValueTuple<int, GameCard> history) return (history.Item1, Copy(history.Item2));

                // Fast-path concrete List<T> types (eliminates Activator.CreateInstance & IEnumerator boxing!)
                if (value is List<GameCard> gcList)
                {
                    int n = gcList.Count;
                    var copy = new List<GameCard>(n);
                    _copies.Add(value, copy);
                    for (int i = 0; i < n; i++) copy.Add((GameCard)Clone(gcList[i]));
                    return copy;
                }
                if (value is List<CardStatus> csList)
                {
                    int n = csList.Count;
                    var copy = new List<CardStatus>(n);
                    _copies.Add(value, copy);
                    for (int i = 0; i < n; i++) copy.Add((CardStatus)Clone(csList[i]));
                    return copy;
                }
                if (value is List<GwentCard> gwList)
                {
                    var copy = new List<GwentCard>(gwList);
                    _copies.Add(value, copy);
                    return copy;
                }
                if (value is List<Effect> efList)
                {
                    int n = efList.Count;
                    var copy = new List<Effect>(n);
                    _copies.Add(value, copy);
                    for (int i = 0; i < n; i++) copy.Add((Effect)Clone(efList[i]));
                    return copy;
                }
                if (value is List<ValueTuple<int, GameCard>> histList)
                {
                    int n = histList.Count;
                    var copy = new List<ValueTuple<int, GameCard>>(n);
                    _copies.Add(value, copy);
                    for (int i = 0; i < n; i++)
                    {
                        var item = histList[i];
                        copy.Add((item.Item1, (GameCard)Clone(item.Item2)));
                    }
                    return copy;
                }
                if (value is List<Categorie> catList)
                {
                    var copy = new List<Categorie>(catList);
                    _copies.Add(value, copy);
                    return copy;
                }
                if (value is List<string> strList)
                {
                    var copy = new List<string>(strList);
                    _copies.Add(value, copy);
                    return copy;
                }
                if (value is List<int> intList)
                {
                    var copy = new List<int>(intList);
                    _copies.Add(value, copy);
                    return copy;
                }

                if (value is Array array && array.Rank == 1)
                {
                    var copy = (Array)array.Clone();
                    _copies.Add(value, copy);
                    if (!IsScalar(type.GetElementType()))
                        for (var i = 0; i < array.Length; i++) copy.SetValue(Clone(array.GetValue(i)), i);
                    return copy;
                }
                if (value is IList list && IsGeneric(type, typeof(List<>)))
                {
                    var copy = (IList)Activator.CreateInstance(type, list.Count);
                    _copies.Add(value, copy);
                    foreach (var entry in list) copy.Add(Clone(entry));
                    return copy;
                }
                if (value is Dictionary<int, string> choices)
                {
                    var copy = new Dictionary<int, string>(choices, choices.Comparer);
                    _copies.Add(value, copy);
                    return copy;
                }
                if (value is HashSet<Effect> effects)
                {
                    var copy = new HashSet<Effect>(effects.Count);
                    _copies.Add(value, copy);
                    foreach (var item in effects) copy.Add((Effect)Clone(item));
                    return copy;
                }
                if (value is not (GameCard or GameRow or GameDeck or CardStatus or CardLocation or ClientGameData or Effect or EffectSet))
                    throw new NotSupportedException($"Unsupported search snapshot state: {type.FullName}.");

                var copier = CompiledCopiers.GetOrAdd(type, BuildCompiledCopier);
                var instance = ShallowCopy(value);
                _copies.Add(value, instance);
                copier(value, instance, this);
                return instance;
            }

            private static Action<object, object, SearchGraph> BuildCompiledCopier(Type type)
            {
                var fields = GetReferenceFields(type);
                if (fields.Length == 0)
                    return static (_, _, _) => { };

                // Emit native IL field-by-field copier (handles private & readonly fields with ZERO reflection overhead!)
                var dm = new DynamicMethod(
                    $"CopyFields_{type.Name}",
                    typeof(void),
                    new[] { typeof(object), typeof(object), typeof(SearchGraph) },
                    typeof(SearchGraph).Module,
                    skipVisibility: true);
                var il = dm.GetILGenerator();
                var srcLocal = il.DeclareLocal(type);
                var dstLocal = il.DeclareLocal(type);

                il.Emit(OpCodes.Ldarg_0);
                il.Emit(OpCodes.Castclass, type);
                il.Emit(OpCodes.Stloc, srcLocal);

                il.Emit(OpCodes.Ldarg_1);
                il.Emit(OpCodes.Castclass, type);
                il.Emit(OpCodes.Stloc, dstLocal);

                foreach (var field in fields)
                {
                    var fType = field.FieldType;
                    if (!fType.IsValueType)
                    {
                        var valLocal = il.DeclareLocal(fType);
                        var skipLabel = il.DefineLabel();

                        il.Emit(OpCodes.Ldloc, srcLocal);
                        il.Emit(OpCodes.Ldfld, field);
                        il.Emit(OpCodes.Stloc, valLocal);

                        il.Emit(OpCodes.Ldloc, valLocal);
                        il.Emit(OpCodes.Brfalse_S, skipLabel);

                        il.Emit(OpCodes.Ldloc, dstLocal);
                        il.Emit(OpCodes.Ldarg_2);
                        il.Emit(OpCodes.Ldloc, valLocal);
                        il.Emit(OpCodes.Call, CloneMethod);
                        il.Emit(OpCodes.Castclass, fType);
                        il.Emit(OpCodes.Stfld, field);

                        il.MarkLabel(skipLabel);
                    }
                    else
                    {
                        il.Emit(OpCodes.Ldloc, dstLocal);
                        il.Emit(OpCodes.Ldarg_2);
                        il.Emit(OpCodes.Ldloc, srcLocal);
                        il.Emit(OpCodes.Ldfld, field);
                        il.Emit(OpCodes.Box, fType);
                        il.Emit(OpCodes.Call, CloneMethod);
                        il.Emit(OpCodes.Unbox_Any, fType);
                        il.Emit(OpCodes.Stfld, field);
                    }
                }

                il.Emit(OpCodes.Ret);
                return (Action<object, object, SearchGraph>)dm.CreateDelegate(typeof(Action<object, object, SearchGraph>));
            }

            private static FieldInfo[] GetReferenceFields(Type type)
            {
                var fields = new List<FieldInfo>();
                var isEffect = typeof(Effect).IsAssignableFrom(type);
                for (var current = type; current != typeof(object); current = current.BaseType)
                {
                    const BindingFlags local = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
                    if (isEffect && current.GetFields(local | BindingFlags.Static).Any(field => !field.IsInitOnly && !field.IsLiteral))
                        throw new NotSupportedException($"Search snapshots cannot isolate static state in {current.FullName}.");
                    fields.AddRange(current.GetFields(local | BindingFlags.Instance).Where(field => !IsScalar(field.FieldType)));
                }
                return fields.ToArray();
            }

            private static bool IsGeneric(Type type, Type definition) => type.IsGenericType && type.GetGenericTypeDefinition() == definition;

            private static bool IsScalar(Type type)
            {
                var underlying = Nullable.GetUnderlyingType(type) ?? type;
                return underlying.IsPrimitive || underlying.IsEnum || underlying == typeof(string);
            }
        }
    }
}
