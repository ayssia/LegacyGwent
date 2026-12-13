using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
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
                IReadOnlyList<IReadOnlyList<string>> publicArchetypes = null)
            {
                var fork = new GwentServerGame(_world._gwentCardTypeService)
                {
                    RNG = rng,
                    _canResumeSearchTurn = true,
                    Players = new Player[] { player0, player1 },
                };
                CopySearchWorld(_world, fork);

                int enemySeat = 1 - mySeat;
                ScrubAndDeterminizeFairly(fork, mySeat, enemySeat, rng, publicArchetypes);

                // Rebuild fresh fair ClientGameData for both seats directly from fork state
                player0.Data = BuildClientGameData(fork, 0);
                player1.Data = BuildClientGameData(fork, 1);
                return fork;
            }

            private static void ScrubAndDeterminizeFairly(
                GwentServerGame fork,
                int mySeat,
                int enemySeat,
                Random rng,
                IReadOnlyList<IReadOnlyList<string>> publicArchetypes)
            {
                // 1. Shuffle my own remaining deck so search never peeks at true future draw order
                ShuffleInPlace(fork.PlayersDeck[mySeat], rng);

                // 2. Collect ONLY publicly visible cards belonging to enemy (board non-concealed, cemetery, revealed hand, leader)
                var enemyFaction = fork.PlayersFaction[enemySeat];
                var seenEnemyIds = new List<string>(32);
                string enemyLeaderId = fork.PlayersLeader[enemySeat].Count > 0 ? fork.PlayersLeader[enemySeat][0].Status.CardId : null;
                if (!string.IsNullOrEmpty(enemyLeaderId)) seenEnemyIds.Add(enemyLeaderId);
                for (int r = 0; r < 3; r++)
                    foreach (var c in fork.PlayersPlace[enemySeat][r])
                        if (!c.Status.Conceal && !string.IsNullOrEmpty(c.Status.CardId))
                            seenEnemyIds.Add(c.Status.CardId);
                foreach (var c in fork.PlayersCemetery[enemySeat])
                    if (!string.IsNullOrEmpty(c.Status.CardId))
                        seenEnemyIds.Add(c.Status.CardId);
                foreach (var c in fork.PlayersHandCard[enemySeat])
                    if (c.Status.IsReveal && !string.IsNullOrEmpty(c.Status.CardId))
                        seenEnemyIds.Add(c.Status.CardId);

                int unrevealedHandCount = 0;
                foreach (var c in fork.PlayersHandCard[enemySeat])
                    if (!c.Status.IsReveal) unrevealedHandCount++;
                int enemyDeckCount = fork.PlayersDeck[enemySeat].Count;
                int totalNeeded = unrevealedHandCount + enemyDeckCount;

                // 3. Sample plausible fair enemy cards from public info (never reads real hidden enemy hand/deck!)
                var sampledIds = SampleFairEnemyCards(enemyFaction, enemyLeaderId, seenEnemyIds, totalNeeded, rng, publicArchetypes);

                // 4. Replace unrevealed enemy hand cards in-place (preserving revealed cards at their exact positions)
                int cursor = 0;
                var enemyHand = fork.PlayersHandCard[enemySeat];
                for (int i = 0; i < enemyHand.Count; i++)
                {
                    if (enemyHand[i].Status.IsReveal) continue;
                    string cid = sampledIds[cursor++];
                    var status = new CardStatus(cid, enemyFaction, RowPosition.MyHand);
                    enemyHand[i] = new GameCard(fork, enemySeat, status, cid);
                }

                // 5. Replace entire enemy deck with remaining fair sampled cards
                var enemyDeck = fork.PlayersDeck[enemySeat];
                enemyDeck.Clear();
                for (int i = 0; i < enemyDeckCount; i++)
                {
                    string cid = sampledIds[cursor++];
                    var status = new CardStatus(cid, enemyFaction, RowPosition.MyDeck);
                    enemyDeck.Add(new GameCard(fork, enemySeat, status, cid));
                }

                // 6. Fairly determinize any face-down concealed enemy board cards (e.g. Scoia'tael Ambush)
                var ambushPool = GetAmbushPool();
                if (ambushPool.Count > 0)
                {
                    var concealedMap = new Dictionary<GameCard, GameCard>(ReferenceEqualityComparer.Instance);
                    for (int r = 0; r < 3; r++)
                    {
                        var row = fork.PlayersPlace[enemySeat][r];
                        var rowPos = r == 0 ? RowPosition.MyRow1 : (r == 1 ? RowPosition.MyRow2 : RowPosition.MyRow3);
                        for (int i = 0; i < row.Count; i++)
                        {
                            if (!row[i].Status.Conceal) continue;
                            string cid = ambushPool[rng.Next(ambushPool.Count)];
                            var status = new CardStatus(cid, enemyFaction, rowPos)
                            {
                                Conceal = true,
                                IsCardBack = true,
                            };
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
                    foreach (var cid in sampledIds)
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
                    MyLeader = g.PlayersLeader[mySeat].Select(x => x.Status).ToList(),
                    EnemyLeader = g.PlayersLeader[enSeat].Select(x => x.Status).ToList(),
                    MyDeckCount = g.PlayersDeck[mySeat].Count,
                    EnemyDeckCount = g.PlayersDeck[enSeat].Count,
                    MyHandCount = g.PlayersHandCard[mySeat].Count + (g.IsPlayersLeader[mySeat] ? 1 : 0),
                    EnemyHandCount = g.PlayersHandCard[enSeat].Count + (g.IsPlayersLeader[enSeat] ? 1 : 0),
                    MyCemeteryCount = g.PlayersCemetery[mySeat].Count,
                    EnemyCemeteryCount = g.PlayersCemetery[enSeat].Count,
                    MyHandCard = g.PlayersHandCard[mySeat].Select(x => x.Status).ToList(),
                    EnemyHandCard = g.PlayersHandCard[enSeat].Select(x => x.Status.IsReveal ? x.Status : new CardStatus(g.PlayersFaction[enSeat])).ToList(),
                    MyCemetery = g.PlayersCemetery[mySeat].Select(x => x.Status).ToList(),
                    EnemyCemetery = g.PlayersCemetery[enSeat].Select(x => x.Status).ToList(),
                    MyStay = g.PlayersStay[mySeat].Select(x => x.Status).ToList(),
                    EnemyStay = g.PlayersStay[enSeat].Select(x => x.Status).ToList(),
                    MyDeck = g.PlayersDeck[mySeat].Select(x => x.Status).ToList(),
                    IsMyTurn = g.GameRound.ToPlayerIndex(g) == mySeat,
                };
                for (int r = 0; r < 3; r++)
                {
                    d.MyPlace[r] = g.PlayersPlace[mySeat][r].Select(x => x.Status).ToList();
                    d.EnemyPlace[r] = g.PlayersPlace[enSeat][r].Select(x => x.Status.Conceal ? new CardStatus(g.PlayersFaction[enSeat]) : x.Status).ToList();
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
            target.GameRowEffect = graph.Copy(source.GameRowEffect);
            target.LastRevealedTarget = graph.Copy(source.LastRevealedTarget);
            return graph;
        }

        private sealed class SearchGraph
        {
            private static readonly Func<object, object> ShallowCopy = typeof(object)
                .GetMethod("MemberwiseClone", BindingFlags.Instance | BindingFlags.NonPublic)
                .CreateDelegate<Func<object, object>>();
            private static readonly ConcurrentDictionary<Type, FieldInfo[]> ReferenceFields = new();
            private readonly Dictionary<object, object> _copies = new(ReferenceEqualityComparer.Instance);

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
                    var copy = new HashSet<Effect>();
                    _copies.Add(value, copy);
                    foreach (var item in effects) copy.Add(Copy(item));
                    return copy;
                }
                if (value is not (GameCard or GameRow or GameDeck or CardStatus or CardLocation or ClientGameData or Effect or EffectSet))
                    throw new NotSupportedException($"Unsupported search snapshot state: {type.FullName}.");

                var fields = ReferenceFields.GetOrAdd(type, GetReferenceFields);
                var instance = ShallowCopy(value);
                _copies.Add(value, instance);
                foreach (var field in fields)
                    field.SetValue(instance, Clone(field.GetValue(value)));
                return instance;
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
