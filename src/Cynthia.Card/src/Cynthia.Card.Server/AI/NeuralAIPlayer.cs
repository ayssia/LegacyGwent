using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Alsein.Extensions;
using Cynthia.Card.AI;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NLog;

namespace Cynthia.Card.Server
{
    /// <summary>
    /// Live fair Neural AI opponent backed by the trained Transformer ONNX model,
    /// enhanced with strictly fair determinized lookahead search (S2: M0 + 2-ply + R3 exact endgame).
    /// Uses strictly player-visible ClientGameData across all 6 Gwent decision types,
    /// with automatic model hot-reload and graceful fallback to GeraltNovaAI.
    /// </summary>
    public sealed partial class NeuralAIPlayer : AIPlayer
    {
        private static readonly Logger Logger = LogManager.GetCurrentClassLogger();
        private static readonly object SessionLock = new object();
        private static InferenceSession _sharedSession;
        private static string _loadedModelPath;
        private static DateTime _loadedWriteUtc;

        private static readonly Lazy<Dictionary<string, short>> CardVocabMap = new Lazy<Dictionary<string, short>>(() =>
        {
            var sorted = GwentMap.CardMap.Keys.OrderBy(k => k, StringComparer.Ordinal).ToList();
            var map = new Dictionary<string, short>(sorted.Count + 2, StringComparer.Ordinal)
            {
                ["<PAD>"] = 0,
                ["<UNK>"] = 1,
            };
            short idx = 2;
            foreach (var id in sorted)
                map[id] = idx++;
            return map;
        });

        private static readonly RowPosition[] MyRows = { RowPosition.MyRow1, RowPosition.MyRow2, RowPosition.MyRow3 };
        private static readonly RowPosition[] EnemyRows = { RowPosition.EnemyRow1, RowPosition.EnemyRow2, RowPosition.EnemyRow3 };

        private readonly InferenceSession _session;
        private readonly int _decisionDelayMs;
        private readonly SearchMode _searchMode;
        private readonly RolloutState _rollout;
        private readonly int _rolloutSeatId;
        private readonly Faction? _forcedMyFaction;
        private readonly Faction? _forcedEnemyFaction;
        private GwentServerGame _liveGame;
        private long _searchSeq;
        private int _smallRound = 1;
        private int _turnInRound = 0;
        private int _mulliganRemaining = 0;
        private bool _isBlueCoin = false;
        private int _balancePoint = 0;

        public NeuralAIPlayer(InferenceSession session)
        {
            _session = session;
            var delayEnv = Environment.GetEnvironmentVariable("GWENT_AI_DELAY_MS");
            _decisionDelayMs = int.TryParse(delayEnv, out var ms) ? Math.Clamp(ms, 0, 3000) : 350;
            _searchMode = ParseSearchMode(Environment.GetEnvironmentVariable("GWENT_AI_SEARCH"));
        }

        private NeuralAIPlayer(
            InferenceSession session,
            RolloutState rollout,
            int seatId,
            Faction myFaction,
            Faction enemyFaction,
            int startRound,
            int startTurn,
            int balancePoint)
        {
            _session = session;
            _decisionDelayMs = 0;
            _searchMode = SearchMode.Off;
            _rollout = rollout;
            _rolloutSeatId = seatId;
            _forcedMyFaction = myFaction;
            _forcedEnemyFaction = enemyFaction;
            _smallRound = startRound;
            _turnInRound = startTurn;
            _balancePoint = balancePoint;
            _isBlueCoin = seatId == rollout.MySeat;
            PlayerName = $"NeuralRollout_S{seatId}";
        }

        internal void AttachGame(GwentServerGame game) => _liveGame = game;

        public static AIPlayer CreateOrFallback()
        {
            var legacy = Environment.GetEnvironmentVariable("GWENT_AI_LEGACY");
            if (string.Equals(legacy, "1", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(legacy, "true", StringComparison.OrdinalIgnoreCase))
            {
                return new GeraltNovaAI();
            }

            var session = TryGetOrReloadSession();
            if (session == null)
            {
                Logger.Warn("NeuralAI ONNX model not found; falling back to GeraltNovaAI.");
                return new GeraltNovaAI();
            }
            return new NeuralAIPlayer(session);
        }

        private static string FindModelPath()
        {
            var envPath = Environment.GetEnvironmentVariable("GWENT_AI_MODEL");
            if (!string.IsNullOrWhiteSpace(envPath) && File.Exists(envPath))
                return envPath;

            // Search upwards from both CurrentDirectory and AppContext.BaseDirectory
            var searchBases = new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory };
            var relCandidates = new[]
            {
                Path.Combine("ai_models", "gwent_ai.onnx"),
                Path.Combine("runs", "gwent_v1_overnight", "best.onnx"),
            };

            foreach (var start in searchBases)
            {
                var dir = new DirectoryInfo(start);
                for (int depth = 0; depth < 8 && dir != null; depth++, dir = dir.Parent)
                {
                    foreach (var rel in relCandidates)
                    {
                        var full = Path.Combine(dir.FullName, rel);
                        if (File.Exists(full)) return full;
                    }
                }
            }
            return null;
        }

        private static InferenceSession TryGetOrReloadSession()
        {
            var path = FindModelPath();
            if (path == null) return null;

            lock (SessionLock)
            {
                try
                {
                    var writeUtc = File.GetLastWriteTimeUtc(path);
                    if (_sharedSession != null &&
                        string.Equals(_loadedModelPath, path, StringComparison.OrdinalIgnoreCase) &&
                        _loadedWriteUtc == writeUtc)
                    {
                        return _sharedSession;
                    }

                    // Copy to memory so training can overwrite gwent_ai.onnx cleanly on Windows without file locking.
                    // IntraOpNumThreads = 1 maximizes throughput under parallel lookahead branch rollouts (bp=8).
                    var bytes = File.ReadAllBytes(path);
                    var opts = new SessionOptions
                    {
                        IntraOpNumThreads = 1,
                        InterOpNumThreads = 1,
                        GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                    };
                    var next = new InferenceSession(bytes, opts);
                    _sharedSession = next;
                    _loadedModelPath = path;
                    _loadedWriteUtc = writeUtc;
                    Logger.Info("Loaded NeuralAI ONNX model: {0} ({1:N0} bytes, updated {2:u})", path, bytes.Length, writeUtc);
                    return _sharedSession;
                }
                catch (Exception ex)
                {
                    Logger.Error(ex, "Failed to load NeuralAI ONNX model from {0}", path);
                    return _sharedSession;
                }
            }
        }

        public override void SetDeckAndName()
        {
            PlayerName = "ai0_name";
            Deck = GwentDeck.CreateBasicDeck(1);
        }

        private Faction ResolveMyFaction()
        {
            if (_forcedMyFaction.HasValue) return _forcedMyFaction.Value;
            if (Data.MyLeader != null && Data.MyLeader.Count > 0 && Data.MyLeader[0] != null)
                return Data.MyLeader[0].Faction;
            if (Deck != null && !string.IsNullOrEmpty(Deck.Leader) && GwentMap.CardMap.TryGetValue(Deck.Leader, out var c))
                return c.Faction;
            return Faction.Neutral;
        }

        private Faction ResolveEnemyFaction()
        {
            if (_forcedEnemyFaction.HasValue) return _forcedEnemyFaction.Value;
            if (Data.EnemyLeader != null && Data.EnemyLeader.Count > 0 && Data.EnemyLeader[0] != null)
                return Data.EnemyLeader[0].Faction;
            return Faction.Neutral;
        }

        public override async Task HandleServerOperation(Operation<ServerOperationType> operation)
        {
            if (_rollout != null && _rollout.ReachedLeaf) return;
            try
            {
                var args = operation.Arguments.ToArray();
                switch (operation.OperationType)
                {
                    case ServerOperationType.GetDragOrPass:
                        await HandleGetDragOrPassAsync();
                        return;

                    case ServerOperationType.GetMulliganInfo:
                        if (_decisionDelayMs > 0) await Task.Delay(_decisionDelayMs / 2);
                        await HandleGetMulliganAsync();
                        return;

                    case ServerOperationType.SelectPlaceCards:
                        if (_decisionDelayMs > 0) await Task.Delay(_decisionDelayMs / 2);
                        await HandleSelectPlaceAsync(args[0].ToType<PlaceSelectCardsInfo>());
                        return;

                    case ServerOperationType.SelectMenuCards:
                        if (_decisionDelayMs > 0) await Task.Delay(_decisionDelayMs / 2);
                        await HandleSelectMenuAsync(args[0].ToType<MenuSelectCardInfo>());
                        return;

                    case ServerOperationType.SelectRow:
                        if (_decisionDelayMs > 0) await Task.Delay(_decisionDelayMs / 2);
                        await HandleSelectRowAsync(args[0].ToType<CardLocation>(), args[1].ToType<IList<RowPosition>>());
                        return;

                    case ServerOperationType.PlayCard:
                        if (_decisionDelayMs > 0) await Task.Delay(_decisionDelayMs / 2);
                        await HandlePlayCardAsync(args[0].ToType<CardLocation>());
                        return;

                    case ServerOperationType.MulliganStart:
                    {
                        var cards = args[0].ToType<IList<CardStatus>>();
                        var total = args[1].ToType<int>();
                        if (cards != null) Data.MyHandCard = cards.ToList();
                        _mulliganRemaining = total;
                        return;
                    }

                    case ServerOperationType.MulliganData:
                    {
                        var idx = args[0].ToType<int>();
                        var card = args[1].ToType<CardStatus>();
                        if (idx >= 0 && idx < Data.MyHandCard.Count)
                        {
                            var oldCard = Data.MyHandCard[idx];
                            Data.MyHandCard[idx] = card;
                            // Keep Data.MyDeck live across multi-step mulligans (server sends SetMyDeck at MulliganEnd).
                            if (Data.MyDeck != null)
                            {
                                if (card != null && !string.IsNullOrEmpty(card.CardId))
                                {
                                    for (int d = 0; d < Data.MyDeck.Count; d++)
                                    {
                                        if (Data.MyDeck[d] != null && Data.MyDeck[d].CardId == card.CardId)
                                        {
                                            Data.MyDeck.RemoveAt(d);
                                            break;
                                        }
                                    }
                                }
                                if (oldCard != null && !string.IsNullOrEmpty(oldCard.CardId))
                                    Data.MyDeck.Add(oldCard);
                            }
                        }
                        _mulliganRemaining = Math.Max(0, _mulliganRemaining - 1);
                        return;
                    }

                    case ServerOperationType.MulliganEnd:
                        _mulliganRemaining = 0;
                        return;

                    case ServerOperationType.SetCoinInfo:
                        _isBlueCoin = args[0].ToType<bool>();
                        return;

                    case ServerOperationType.BigRoundShowPoint:
                        _smallRound = Math.Min(3, _smallRound + 1);
                        _turnInRound = 0;
                        return;

                    default:
                        await base.HandleServerOperation(operation);
                        return;
                }
            }
            catch (Exception ex)
            {
                if (_rollout != null)
                {
                    Interlocked.Increment(ref _rollout.FallbackCount);
                    _rollout.ForkGame?.StopSearchSimulation();
                    try { await SendAsync(Operation.Create(UserOperationType.RoundOperate, new RoundInfo { IsPass = true })); }
                    catch { }
                    return;
                }
                Logger.Error(ex, "NeuralAI decision failed on {0}; invoking safe fallback.", operation.OperationType);
                await EmergencyFallbackAsync(operation);
            }
        }

        private async Task HandleGetDragOrPassAsync()
        {
            _turnInRound++;
            var builder = new TokenBuilder();
            AddStandardZones(builder, null, null, null);

            var actions = new List<RoundInfo>(48);
            var actInts = new List<short>(48 * 5);
            var actFloats = new List<float>(48 * 12);

            actions.Add(new RoundInfo { IsPass = true });
            AddAction(actInts, actFloats, 0, -1, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

            var playable = new List<(int HandIdx, CardStatus Card, RowPosition SrcRow, int SrcIdx)>();
            for (int i = 0; i < Data.MyHandCard.Count; i++)
            {
                var c = Data.MyHandCard[i];
                if (c != null && !string.IsNullOrEmpty(c.CardId))
                    playable.Add((i, c, RowPosition.MyHand, i));
            }
            if (Data.IsMyLeader && Data.MyLeader != null && Data.MyLeader.Count > 0 && Data.MyLeader[0] != null)
                playable.Add((-1, Data.MyLeader[0], RowPosition.MyLeader, 0));

            foreach (var (handIdx, card, srcRow, srcIdx) in playable)
            {
                if (!GwentMap.CardMap.TryGetValue(card.CardId, out var info)) continue;
                int primaryTok = builder.GetTokenIndex(srcRow, srcIdx);
                var useInfo = info.CardUseInfo;

                if (useInfo == CardUseInfo.AnyPlace || useInfo == CardUseInfo.MyPlace || useInfo == CardUseInfo.EnemyPlace)
                {
                    if (actions.Count >= 128) break;
                    actions.Add(new RoundInfo
                    {
                        IsPass = false,
                        HandCardIndex = handIdx,
                        CardLocation = new CardLocation { RowPosition = RowPosition.SpecialPlace, CardIndex = 0 },
                    });
                    AddAction(actInts, actFloats, 2, primaryTok, 0, -1, -1,
                        0, 0, 0, 0, 0, 0, 0, 0, useInfo == CardUseInfo.EnemyPlace ? 1f : 0f,
                        (card.Strength + card.HealthStatus) / 30f, 0, 0);
                }
                else
                {
                    var placements = EnumerateSmartPlacements(useInfo);
                    if (placements.Count == 0)
                    {
                        if (actions.Count < 128)
                        {
                            actions.Add(new RoundInfo
                            {
                                IsPass = false,
                                HandCardIndex = handIdx,
                                CardLocation = new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 },
                            });
                            AddAction(actInts, actFloats, 1, primaryTok, 0, -1, -1,
                                0, 1f, 0, 0, 0, 0, 0, 0, 0, (card.Strength + card.HealthStatus) / 30f, 0, 0);
                        }
                    }
                    else
                    {
                        foreach (var loc in placements)
                        {
                            if (actions.Count >= 128) break;
                            actions.Add(new RoundInfo { IsPass = false, HandCardIndex = handIdx, CardLocation = loc });
                            AddPlacementAction(builder, actInts, actFloats, 1, primaryTok, loc, card.Strength + card.HealthStatus);
                        }
                    }
                }
            }

            if (_rollout != null)
            {
                await HandleRolloutDragOrPassAsync(builder, actions, actInts, actFloats);
                return;
            }

            var sw = Stopwatch.StartNew();
            int chosenIdx = await ChooseLivePlayOrPassAsync(builder, actions, actInts, actFloats);
            sw.Stop();
            int remDelay = _decisionDelayMs - (int)sw.ElapsedMilliseconds;
            if (remDelay > 0) await Task.Delay(remDelay);

            var chosen = actions[chosenIdx];
            if (!chosen.IsPass && chosen.HandCardIndex == -1) Data.IsMyLeader = false;
            await SendAsync(Operation.Create(UserOperationType.RoundOperate, chosen));
        }

        private async Task HandleGetMulliganAsync()
        {
            var builder = new TokenBuilder();
            AddStandardZones(builder, null, null, null);

            var actions = new List<int>(12);
            var actInts = new List<short>(12 * 5);
            var actFloats = new List<float>(12 * 12);

            actions.Add(-1);
            AddAction(actInts, actFloats, 4, -1, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

            for (int i = 0; i < Data.MyHandCard.Count && actions.Count < 128; i++)
            {
                var c = Data.MyHandCard[i];
                if (c == null) continue;
                int tokIdx = builder.GetTokenIndex(RowPosition.MyHand, i);
                actions.Add(i);
                AddAction(actInts, actFloats, 3, tokIdx, 0, -1, -1,
                    0, 0, 0, 0, (i + 0.5f) / Math.Max(1, Data.MyHandCard.Count),
                    0, 0, 0, 0, (c.Strength + c.HealthStatus) / 30f, 0, 0);
            }

            int chosenIdx = 0;
            if (actions.Count > 1)
            {
                var (logits, _) = Infer(builder, 1, 0, 9, _mulliganRemaining, true, 0, false, actions.Count, actInts, actFloats);
                float bestVal = float.NegativeInfinity;
                for (int a = 0; a < logits.Length; a++)
                {
                    if (logits[a] > bestVal) { bestVal = logits[a]; chosenIdx = a; }
                }

                // Royal Decree (12001) pulls strictly a Gold Unit from MyDeck (+2 boost).
                // If Royal Decree is in hand and 0 Gold Units remain in MyDeck, tucking a Gold Unit back
                // guarantees a live +2-boosted Gold tutor + fresh draw instead of a strictly 0-point brick.
                chosenIdx = ApplyRoyalDecreeMulliganGuard(actions, logits, chosenIdx);
            }
            await SendAsync(Operation.Create(UserOperationType.MulliganInfo, actions[chosenIdx]));
        }

        private int ApplyRoyalDecreeMulliganGuard(List<int> actions, float[] logits, int defaultIdx)
        {
            const string RoyalDecreeId = "12001";
            if (Data?.MyHandCard == null || Data.MyDeck == null || Data.MyDeck.Count == 0)
                return defaultIdx;

            int decreeActionIdx = -1;
            var goldUnitActionIndices = new List<int>(4);
            for (int a = 1; a < actions.Count; a++)
            {
                int handIdx = actions[a];
                if (handIdx < 0 || handIdx >= Data.MyHandCard.Count) continue;
                var c = Data.MyHandCard[handIdx];
                if (c == null || string.IsNullOrEmpty(c.CardId)) continue;
                if (c.CardId == RoyalDecreeId)
                {
                    decreeActionIdx = a;
                }
                else if (c.Group == Group.Gold && c.Type == CardType.Unit)
                {
                    goldUnitActionIndices.Add(a);
                }
            }
            if (decreeActionIdx < 0) return defaultIdx;

            bool hasGoldUnitInDeck = false;
            foreach (var dc in Data.MyDeck)
            {
                if (dc != null && dc.Group == Group.Gold && dc.Type == CardType.Unit)
                {
                    hasGoldUnitInDeck = true;
                    break;
                }
            }
            if (hasGoldUnitInDeck) return defaultIdx;

            // 0 Gold Units in deck while holding Royal Decree!
            if (goldUnitActionIndices.Count > 0)
            {
                // Tuck the Gold Unit with highest neural-net mulligan logit back into deck.
                int bestGoldAct = goldUnitActionIndices[0];
                float bestGoldLogit = logits[bestGoldAct];
                for (int i = 1; i < goldUnitActionIndices.Count; i++)
                {
                    int act = goldUnitActionIndices[i];
                    if (logits[act] > bestGoldLogit) { bestGoldLogit = logits[act]; bestGoldAct = act; }
                }
                return bestGoldAct;
            }

            // No Gold Units in deck AND none in hand -> Royal Decree is permanently bricked at 0 pts; swap it out.
            return decreeActionIdx;
        }

        private async Task HandleSelectPlaceAsync(PlaceSelectCardsInfo info)
        {
            var allLegal = info.CanSelect.CardsPartToLocation().ToList();
            if (allLegal.Count == 0 || info.SelectCount <= 0)
            {
                await SendAsync(Operation.Create(UserOperationType.SelectPlaceCardsInfo, new List<CardLocation>()));
                return;
            }

            int need = Math.Min(info.SelectCount, allLegal.Count);
            var picked = new List<CardLocation>(need);
            var pickedSet = new HashSet<(RowPosition, int)>();
            var remaining = new List<CardLocation>(allLegal);

            for (int step = 0; step < need && remaining.Count > 0; step++)
            {
                var selectableSet = new HashSet<(RowPosition, int)>(remaining.Select(l => (l.RowPosition, l.CardIndex)));
                var builder = new TokenBuilder();
                AddStandardZones(builder, selectableSet, pickedSet, info.SelectCard);

                short triggerIdx = ResolveCardIdxAt(info.SelectCard);
                var actInts = new List<short>(remaining.Count * 5);
                var actFloats = new List<float>(remaining.Count * 12);
                int count = Math.Min(remaining.Count, 128);

                for (int i = 0; i < count; i++)
                {
                    var loc = remaining[i];
                    int tokIdx = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex);
                    short tRow = ToTargetRowId(loc.RowPosition);
                    GetRowStats(loc.RowPosition, out float rowPts, out int rowCnt, out float rowHaz, out float rowWea, out float rowMax);

                    int leftTok = -1, rightTok = -1;
                    float leftCrew = 0, rightCrew = 0;
                    if (loc.RowPosition.IsOnPlace())
                    {
                        var rowList = Data.GetRow(loc.RowPosition);
                        if (rowList != null)
                        {
                            if (loc.CardIndex - 1 >= 0 && loc.CardIndex - 1 < rowList.Count)
                            {
                                leftTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex - 1);
                                leftCrew = rowList[loc.CardIndex - 1]?.CrewCount ?? 0;
                            }
                            if (loc.CardIndex + 1 < rowList.Count)
                            {
                                rightTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex + 1);
                                rightCrew = rowList[loc.CardIndex + 1]?.CrewCount ?? 0;
                            }
                        }
                    }

                    var targetCard = SafeGetCard(loc);
                    float curPow = targetCard != null && !targetCard.Conceal && !targetCard.IsCardBack
                        ? (targetCard.Strength + targetCard.HealthStatus) : 0f;

                    AddAction(actInts, actFloats, 5, tokIdx, tRow, leftTok, rightTok,
                        rowPts / 50f, rowCnt / 9f, rowHaz, rowWea,
                        rowCnt > 0 ? (loc.CardIndex + 0.5f) / rowCnt : 0f,
                        (leftTok >= 0 && rightTok >= 0) ? 1f : 0f,
                        leftCrew / 3f, rightCrew / 3f,
                        IsEnemyZone(loc.RowPosition) ? 1f : 0f,
                        curPow / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f);
                }

                int chosenIdx = count <= 1 ? 0 : InferArgmax(builder, 2, triggerIdx, 0, Math.Max(1, info.SelectCount - pickedSet.Count), false, info.Range, false, count, actInts, actFloats);
                var chosenLoc = remaining[chosenIdx];
                picked.Add(chosenLoc);
                pickedSet.Add((chosenLoc.RowPosition, chosenLoc.CardIndex));
                remaining.RemoveAt(chosenIdx);
            }

            await SendAsync(Operation.Create(UserOperationType.SelectPlaceCardsInfo, picked));
        }

        private async Task HandleSelectMenuAsync(MenuSelectCardInfo info)
        {
            if (info.SelectList == null || info.SelectList.Count == 0)
            {
                await SendAsync(Operation.Create(UserOperationType.SelectMenuCardsInfo, new List<int>()));
                return;
            }

            bool isCoinBid = info.Title != null && info.Title.Contains("后手价值");
            short titleId = ClassifyMenuTitle(info.Title);
            short triggerIdx = (Data.MyStay != null && Data.MyStay.Count > 0 && Data.MyStay[0] != null)
                ? GetCardIndex(Data.MyStay[0].CardId) : (short)0;

            int maxNeed = Math.Min(info.SelectCount, info.SelectList.Count);
            var picked = new List<int>(maxNeed);
            var pickedSet = new HashSet<int>();

            for (int step = 0; step < maxNeed; step++)
            {
                var builder = new TokenBuilder();
                var optionTokenMap = new int[info.SelectList.Count];
                Array.Fill(optionTokenMap, -1);
                for (int i = 0; i < info.SelectList.Count; i++)
                {
                    var card = info.SelectList[i];
                    bool already = pickedSet.Contains(i);
                    short modeHash = ComputeMenuModeHash(card, isCoinBid);
                    optionTokenMap[i] = builder.AddCardToken(card, 15,
                        (i + 0.5f) / Math.Max(1, info.SelectList.Count),
                        !already, already, false, card == null || card.IsCardBack, modeHash);
                }
                AddStandardZones(builder, null, null, null);

                var actions = new List<int>(info.SelectList.Count + 1);
                var actInts = new List<short>((info.SelectList.Count + 1) * 5);
                var actFloats = new List<float>((info.SelectList.Count + 1) * 12);

                if (info.IsCanOver)
                {
                    actions.Add(-1);
                    AddAction(actInts, actFloats, 7, -1, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                }
                for (int i = 0; i < info.SelectList.Count && actions.Count < 128; i++)
                {
                    if (pickedSet.Contains(i)) continue;
                    var card = info.SelectList[i];
                    float numVal = (card != null && !card.IsCardBack) ? (card.Strength + card.HealthStatus) : 0f;
                    actions.Add(i);
                    AddAction(actInts, actFloats, 6, optionTokenMap[i], 0, -1, -1,
                        0, 0, 0, 0, (i + 0.5f) / Math.Max(1, info.SelectList.Count),
                        0, 0, 0, 0, numVal / 30f, 0, 0);
                }

                int chosenIdx = actions.Count <= 1 ? 0 : InferArgmax(builder, 3, triggerIdx, titleId,
                    Math.Max(1, info.SelectCount - pickedSet.Count), info.IsCanOver, 0, isCoinBid, actions.Count, actInts, actFloats);
                int choice = actions[chosenIdx];
                if (choice == -1) break;
                picked.Add(choice);
                pickedSet.Add(choice);
                if (isCoinBid)
                {
                    _balancePoint = info.SelectList[choice].Strength;
                    break;
                }
            }

            await SendAsync(Operation.Create(UserOperationType.SelectMenuCardsInfo, picked));
        }

        private async Task HandleSelectRowAsync(CardLocation selectCard, IList<RowPosition> rowPart)
        {
            if (rowPart == null || rowPart.Count == 0)
            {
                await SendAsync(Operation.Create(UserOperationType.SelectRowInfo, RowPosition.Banish));
                return;
            }
            var builder = new TokenBuilder();
            AddStandardZones(builder, null, null, selectCard);
            short triggerIdx = ResolveCardIdxAt(selectCard);

            int count = Math.Min(rowPart.Count, 128);
            var actInts = new List<short>(count * 5);
            var actFloats = new List<float>(count * 12);
            for (int i = 0; i < count; i++)
            {
                var rp = rowPart[i];
                GetRowStats(rp, out float rowPts, out int rowCnt, out float rowHaz, out float rowWea, out float rowMax);
                AddAction(actInts, actFloats, 8, -1, ToTargetRowId(rp), -1, -1,
                    rowPts / 50f, rowCnt / 9f, rowHaz, rowWea, 0, 0, 0, 0,
                    IsEnemyZone(rp) ? 1f : 0f, rowPts / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f);
            }

            int chosenIdx = count <= 1 ? 0 : InferArgmax(builder, 4, triggerIdx, 0, 1, false, 0, false, count, actInts, actFloats);
            await SendAsync(Operation.Create(UserOperationType.SelectRowInfo, rowPart[chosenIdx]));
        }

        private async Task HandlePlayCardAsync(CardLocation location)
        {
            var builder = new TokenBuilder();
            AddStandardZones(builder, null, null, location);
            var card = SafeGetCard(location);
            short triggerIdx = card != null ? GetCardIndex(card.CardId) : (short)1;
            int primaryTok = builder.GetTokenIndex(location.RowPosition, location.CardIndex);

            CardUseInfo useInfo = CardUseInfo.MyRow;
            if (card != null && !string.IsNullOrEmpty(card.CardId) && GwentMap.CardMap.TryGetValue(card.CardId, out var gi))
                useInfo = gi.CardUseInfo;

            var placements = EnumerateSmartPlacements(useInfo);
            var actions = new List<CardLocation>(Math.Max(1, placements.Count));
            var actInts = new List<short>(Math.Max(1, placements.Count) * 5);
            var actFloats = new List<float>(Math.Max(1, placements.Count) * 12);

            if (placements.Count == 0)
            {
                actions.Add(new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 });
                AddAction(actInts, actFloats, 9, primaryTok, 0, -1, -1, 0, 1f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
            }
            else
            {
                float pow = card != null ? (card.Strength + card.HealthStatus) : 0f;
                foreach (var loc in placements)
                {
                    if (actions.Count >= 128) break;
                    actions.Add(loc);
                    AddPlacementAction(builder, actInts, actFloats, 9, primaryTok, loc, pow);
                }
            }

            int chosenIdx = actions.Count <= 1 ? 0 : InferArgmax(builder, 5, triggerIdx, 0, 1, false, 0, false, actions.Count, actInts, actFloats);
            await SendAsync(Operation.Create(UserOperationType.PlayCardInfo, actions[chosenIdx]));
        }

        private int InferArgmax(
            TokenBuilder pubBuilder,
            short decType, short triggerCardIdx, short menuTitleId,
            int selectRemaining, bool isCanOver, int splashRange, bool isCoinBid,
            int actLen, List<short> actIntsList, List<float> actFloatsList)
        {
            var (logits, _) = Infer(pubBuilder, decType, triggerCardIdx, menuTitleId,
                selectRemaining, isCanOver, splashRange, isCoinBid, actLen, actIntsList, actFloatsList);
            int best = 0;
            float bestVal = float.NegativeInfinity;
            for (int a = 0; a < logits.Length; a++)
            {
                if (logits[a] > bestVal) { bestVal = logits[a]; best = a; }
            }
            return best;
        }

        private (float[] Logits, float PubValue) Infer(
            TokenBuilder pubBuilder,
            short decType, short triggerCardIdx, short menuTitleId,
            int selectRemaining, bool isCanOver, int splashRange, bool isCoinBid,
            int actLen, List<short> actIntsList, List<float> actFloatsList)
        {
            var gFloatsArr = BuildGlobalFloats(selectRemaining, isCanOver, splashRange, isCoinBid);
            int facPair = ((int)ResolveMyFaction() & 7) * 8 + ((int)ResolveEnemyFaction() & 7);

            var gInts = new DenseTensor<long>(new[] { 1, 4 });
            gInts[0, 0] = decType;
            gInts[0, 1] = triggerCardIdx;
            gInts[0, 2] = menuTitleId;
            gInts[0, 3] = Math.Clamp(facPair, 0, 63);

            var gFloats = new DenseTensor<float>(gFloatsArr, new[] { 1, 64 });

            int pubLen = Math.Max(1, pubBuilder.Count);
            var pubInts = new DenseTensor<long>(new[] { 1, pubLen, 6 });
            var pubFloats = new DenseTensor<float>(new[] { 1, pubLen, 20 });
            var pubValid = new DenseTensor<bool>(new[] { 1, pubLen });
            var pIntsRaw = pubBuilder.Ints;
            var pFloatsRaw = pubBuilder.Floats;
            for (int t = 0; t < pubBuilder.Count; t++)
            {
                pubValid[0, t] = true;
                for (int k = 0; k < 6; k++) pubInts[0, t, k] = pIntsRaw[t * 6 + k];
                for (int k = 0; k < 20; k++) pubFloats[0, t, k] = pFloatsRaw[t * 20 + k];
            }

            var actInts = new DenseTensor<long>(new[] { 1, actLen, 5 });
            var actFloats = new DenseTensor<float>(new[] { 1, actLen, 12 });
            var actValid = new DenseTensor<bool>(new[] { 1, actLen });
            for (int a = 0; a < actLen; a++)
            {
                actValid[0, a] = true;
                for (int k = 0; k < 5; k++) actInts[0, a, k] = actIntsList[a * 5 + k];
                for (int k = 0; k < 12; k++) actFloats[0, a, k] = actFloatsList[a * 12 + k];
            }

            var inputs = new List<NamedOnnxValue>(8)
            {
                NamedOnnxValue.CreateFromTensor("global_ints", gInts),
                NamedOnnxValue.CreateFromTensor("global_floats", gFloats),
                NamedOnnxValue.CreateFromTensor("pub_ints", pubInts),
                NamedOnnxValue.CreateFromTensor("pub_floats", pubFloats),
                NamedOnnxValue.CreateFromTensor("pub_valid", pubValid),
                NamedOnnxValue.CreateFromTensor("act_ints", actInts),
                NamedOnnxValue.CreateFromTensor("act_floats", actFloats),
                NamedOnnxValue.CreateFromTensor("act_valid", actValid),
            };

            using var results = _session.Run(inputs);
            var logitsTensor = results[0].AsTensor<float>();
            var logits = new float[actLen];
            for (int a = 0; a < actLen; a++) logits[a] = logitsTensor[0, a];

            float pubVal = 0f;
            if (results.Count > 1)
                pubVal = results[1].AsTensor<float>().GetValue(0);
            return (logits, pubVal);
        }

        private float[] BuildGlobalFloats(int selectRemaining, bool isCanOver, int splashRange, bool isCoinBid)
        {
            var g = new float[64];
            g[Math.Clamp(_smallRound - 1, 0, 2)] = 1f;
            g[3] = Data.MyWinCount;
            g[4] = Data.EnemyWinCount;
            g[5] = (_smallRound >= 3 || Data.EnemyWinCount >= 1) ? 1f : 0f;
            g[6] = (_smallRound == 2 && Data.MyWinCount == 1 && Data.EnemyWinCount == 0) ? 1f : 0f;

            int myTot = Data.MyRow1Point + Data.MyRow2Point + Data.MyRow3Point;
            int enTot = Data.EnemyRow1Point + Data.EnemyRow2Point + Data.EnemyRow3Point;
            int diff = myTot - enTot;
            g[7] = myTot / 100f;
            g[8] = enTot / 100f;
            g[9] = Math.Clamp(diff / 50f, -4f, 4f);
            g[10] = MathF.Tanh(diff / 15f);
            g[11] = diff > 0 ? 1f : (diff < 0 ? -1f : 0f);

            int myPlayable = Data.MyHandCard.Count + (Data.IsMyLeader ? 1 : 0);
            int enPlayable = Data.EnemyHandCount;
            g[12] = myPlayable / 10f;
            g[13] = enPlayable / 10f;
            g[14] = (myPlayable - enPlayable) / 5f;
            g[15] = Data.MyDeckCount / 25f;
            g[16] = Data.EnemyDeckCount / 25f;
            g[17] = Data.MyCemeteryCount / 25f;
            g[18] = Data.EnemyCemeteryCount / 25f;
            g[19] = Data.IsMyLeader ? 1f : 0f;
            g[20] = Data.IsEnemyLeader ? 1f : 0f;
            g[21] = Data.IsMyPlayerPass ? 1f : 0f;
            g[22] = Data.IsEnemyPlayerPass ? 1f : 0f;
            g[23] = _isBlueCoin ? 1f : 0f;
            g[24] = _balancePoint / 15f;
            g[25] = Math.Clamp(selectRemaining / 5f, 0f, 3f);
            g[26] = isCanOver ? 1f : 0f;
            g[27] = splashRange / 3f;
            g[28] = _turnInRound / 20f;

            g[29] = Data.MyRow1Point / 50f;
            g[30] = Data.MyRow2Point / 50f;
            g[31] = Data.MyRow3Point / 50f;
            g[32] = Data.EnemyRow1Point / 50f;
            g[33] = Data.EnemyRow2Point / 50f;
            g[34] = Data.EnemyRow3Point / 50f;

            int myBoardCnt = 0, enBoardCnt = 0;
            float myMaxBoard = 0f, enMaxBoard = 0f;
            for (int r = 0; r < 3; r++)
            {
                int mc = Data.MyPlace[r].Count;
                int ec = Data.EnemyPlace[r].Count;
                myBoardCnt += mc;
                enBoardCnt += ec;
                g[35 + r] = mc / 9f;
                g[38 + r] = ec / 9f;
                g[41 + r] = WeatherSign(Data.MyRowStatus[r]);
                g[44 + r] = WeatherSign(Data.EnemyRowStatus[r]);
                g[47 + r] = (int)Data.MyRowStatus[r] / 12f;
                g[50 + r] = (int)Data.EnemyRowStatus[r] / 12f;

                foreach (var c in Data.MyPlace[r])
                    if (c != null) myMaxBoard = MathF.Max(myMaxBoard, c.Strength + c.HealthStatus);
                foreach (var c in Data.EnemyPlace[r])
                    if (c != null && !c.Conceal && !c.IsCardBack) enMaxBoard = MathF.Max(enMaxBoard, c.Strength + c.HealthStatus);
            }

            float handUnitSum = 0f, handMaxUnit = 0f;
            int handSpecials = 0;
            foreach (var c in Data.MyHandCard)
            {
                if (c == null) continue;
                if (c.Type == CardType.Unit)
                {
                    float p = c.Strength + c.HealthStatus;
                    handUnitSum += p;
                    if (p > handMaxUnit) handMaxUnit = p;
                }
                else handSpecials++;
            }
            g[53] = handUnitSum / 50f;
            g[54] = handMaxUnit / 20f;
            g[55] = handSpecials / 5f;
            g[56] = myMaxBoard / 25f;
            g[57] = enMaxBoard / 25f;
            g[58] = (myMaxBoard - enMaxBoard) / 20f;
            g[59] = isCoinBid ? 1f : 0f;
            g[60] = _mulliganRemaining / 3f;
            g[61] = myBoardCnt / 18f;
            g[62] = enBoardCnt / 18f;
            g[63] = (Data.MyWinCount == 1 && Data.EnemyWinCount == 0 && diff == 0 && Data.IsEnemyPlayerPass) ? 1f : 0f;
            return g;
        }

        private void AddStandardZones(TokenBuilder b, HashSet<(RowPosition, int)> sel, HashSet<(RowPosition, int)> alr, CardLocation trig)
        {
            bool IsSel(RowPosition r, int i) => sel != null && sel.Contains((r, i));
            bool IsAlr(RowPosition r, int i) => alr != null && alr.Contains((r, i));
            bool IsTrg(RowPosition r, int i) => trig != null && trig.RowPosition == r && trig.CardIndex == i;

            for (int i = 0; i < Data.MyStay.Count; i++)
                b.AddLocatedCard(Data.MyStay[i], RowPosition.MyStay, i, 14, 0f, IsSel(RowPosition.MyStay, i), IsAlr(RowPosition.MyStay, i), IsTrg(RowPosition.MyStay, i), false);

            for (int i = 0; i < Data.MyHandCard.Count; i++)
                b.AddLocatedCard(Data.MyHandCard[i], RowPosition.MyHand, i, 1, (i + 0.5f) / Math.Max(1, Data.MyHandCard.Count),
                    IsSel(RowPosition.MyHand, i), IsAlr(RowPosition.MyHand, i), IsTrg(RowPosition.MyHand, i), false);

            if (Data.IsMyLeader && Data.MyLeader != null && Data.MyLeader.Count > 0)
                b.AddLocatedCard(Data.MyLeader[0], RowPosition.MyLeader, 0, 2, 0f, IsSel(RowPosition.MyLeader, 0), IsAlr(RowPosition.MyLeader, 0), IsTrg(RowPosition.MyLeader, 0), false);

            if (Data.IsEnemyLeader && Data.EnemyLeader != null && Data.EnemyLeader.Count > 0)
                b.AddLocatedCard(Data.EnemyLeader[0], RowPosition.EnemyLeader, 0, 13, 0f, IsSel(RowPosition.EnemyLeader, 0), IsAlr(RowPosition.EnemyLeader, 0), IsTrg(RowPosition.EnemyLeader, 0), false);

            for (int r = 0; r < 3; r++)
            {
                var rp = MyRows[r];
                var row = Data.MyPlace[r];
                for (int i = 0; i < row.Count; i++)
                    b.AddLocatedCard(row[i], rp, i, (short)(3 + r), (i + 0.5f) / Math.Max(1, row.Count),
                        IsSel(rp, i), IsAlr(rp, i), IsTrg(rp, i), false);
            }
            for (int r = 0; r < 3; r++)
            {
                var rp = EnemyRows[r];
                var row = Data.EnemyPlace[r];
                for (int i = 0; i < row.Count; i++)
                {
                    var c = row[i];
                    bool mask = c == null || c.Conceal || c.IsCardBack;
                    b.AddLocatedCard(c, rp, i, (short)(6 + r), (i + 0.5f) / Math.Max(1, row.Count),
                        IsSel(rp, i), IsAlr(rp, i), IsTrg(rp, i), mask);
                }
            }

            for (int i = 0; i < Data.EnemyHandCard.Count; i++)
            {
                var c = Data.EnemyHandCard[i];
                bool s = IsSel(RowPosition.EnemyHand, i);
                bool rev = c != null && c.IsReveal && !c.IsCardBack;
                if (rev || s)
                    b.AddLocatedCard(c, RowPosition.EnemyHand, i, 12, (i + 0.5f) / Math.Max(1, Data.EnemyHandCard.Count),
                        s, IsAlr(RowPosition.EnemyHand, i), IsTrg(RowPosition.EnemyHand, i), !rev);
            }

            int myCemStart = Math.Max(0, Data.MyCemetery.Count - 18);
            for (int i = myCemStart; i < Data.MyCemetery.Count; i++)
                b.AddCardToken(Data.MyCemetery[i], 9, 0f, false, false, false, false, 0);

            int enCemStart = Math.Max(0, Data.EnemyCemetery.Count - 18);
            for (int i = enCemStart; i < Data.EnemyCemetery.Count; i++)
                b.AddCardToken(Data.EnemyCemetery[i], 10, 0f, false, false, false, false, 0);

            if (Data.MyDeck != null && Data.MyDeck.Count > 0)
            {
                foreach (var c in Data.MyDeck.Where(x => x != null && !string.IsNullOrEmpty(x.CardId)).OrderBy(x => x.CardId, StringComparer.Ordinal).Take(24))
                    b.AddCardToken(c, 11, 0f, false, false, false, false, 0);
            }
        }

        private List<CardLocation> EnumerateSmartPlacements(CardUseInfo range)
        {
            var res = new List<CardLocation>(12);
            if (range == CardUseInfo.AnyPlace || range == CardUseInfo.MyPlace || range == CardUseInfo.EnemyPlace)
            {
                res.Add(new CardLocation { RowPosition = RowPosition.SpecialPlace, CardIndex = 0 });
                return res;
            }
            void AddRowSlots(RowPosition rp, IList<CardStatus> row)
            {
                int cnt = row.Count;
                if (cnt >= GwentGlobalSetting.RowMaxCount) return;
                if (cnt == 0) { res.Add(new CardLocation { RowPosition = rp, CardIndex = 0 }); return; }
                if (cnt == 1) { res.Add(new CardLocation { RowPosition = rp, CardIndex = 0 }); res.Add(new CardLocation { RowPosition = rp, CardIndex = 1 }); return; }
                int bestMid = cnt / 2, bestCrew = -1;
                for (int idx = 1; idx < cnt; idx++)
                {
                    int crew = (row[idx - 1]?.CrewCount ?? 0) + (row[idx]?.CrewCount ?? 0);
                    if (crew > bestCrew) { bestCrew = crew; bestMid = idx; }
                }
                res.Add(new CardLocation { RowPosition = rp, CardIndex = 0 });
                res.Add(new CardLocation { RowPosition = rp, CardIndex = bestMid });
                res.Add(new CardLocation { RowPosition = rp, CardIndex = cnt });
            }
            if (range == CardUseInfo.MyRow || range == CardUseInfo.AnyRow)
            {
                AddRowSlots(RowPosition.MyRow1, Data.MyPlace[0]);
                AddRowSlots(RowPosition.MyRow2, Data.MyPlace[1]);
                AddRowSlots(RowPosition.MyRow3, Data.MyPlace[2]);
            }
            if (range == CardUseInfo.EnemyRow || range == CardUseInfo.AnyRow)
            {
                AddRowSlots(RowPosition.EnemyRow1, Data.EnemyPlace[0]);
                AddRowSlots(RowPosition.EnemyRow2, Data.EnemyPlace[1]);
                AddRowSlots(RowPosition.EnemyRow3, Data.EnemyPlace[2]);
            }
            return res;
        }

        private void AddPlacementAction(TokenBuilder b, List<short> ints, List<float> floats, short kind, int primaryTok, CardLocation loc, float cardPow)
        {
            short tRow = ToTargetRowId(loc.RowPosition);
            GetRowStats(loc.RowPosition, out float rowPts, out int rowCnt, out float rowHaz, out float rowWea, out float rowMax);
            int leftTok = -1, rightTok = -1;
            float leftCrew = 0, rightCrew = 0;
            if (loc.RowPosition.IsOnPlace())
            {
                var row = Data.GetRow(loc.RowPosition);
                if (row != null)
                {
                    if (loc.CardIndex - 1 >= 0 && loc.CardIndex - 1 < row.Count) { leftTok = b.GetTokenIndex(loc.RowPosition, loc.CardIndex - 1); leftCrew = row[loc.CardIndex - 1]?.CrewCount ?? 0; }
                    if (loc.CardIndex >= 0 && loc.CardIndex < row.Count) { rightTok = b.GetTokenIndex(loc.RowPosition, loc.CardIndex); rightCrew = row[loc.CardIndex]?.CrewCount ?? 0; }
                }
            }
            AddAction(ints, floats, kind, primaryTok, tRow, leftTok, rightTok,
                rowPts / 50f, rowCnt / 9f, rowHaz, rowWea,
                (loc.CardIndex + 0.5f) / Math.Max(1, rowCnt + 1),
                (leftTok >= 0 && rightTok >= 0) ? 1f : 0f,
                leftCrew / 3f, rightCrew / 3f,
                IsEnemyZone(loc.RowPosition) ? 1f : 0f,
                cardPow / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f);
        }

        private static void AddAction(List<short> ints, List<float> floats, short kind, int primaryTok, short targetRow, int leftNbr, int rightNbr,
            float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7, float f8, float f9, float f10, float f11)
        {
            ints.Add(kind); ints.Add((short)primaryTok); ints.Add(targetRow); ints.Add((short)leftNbr); ints.Add((short)rightNbr);
            floats.Add(f0); floats.Add(f1); floats.Add(f2); floats.Add(f3); floats.Add(f4); floats.Add(f5);
            floats.Add(f6); floats.Add(f7); floats.Add(f8); floats.Add(f9); floats.Add(f10); floats.Add(f11);
        }

        private static short GetCardIndex(string cardId) =>
            string.IsNullOrEmpty(cardId) ? (short)1 : (CardVocabMap.Value.TryGetValue(cardId, out var idx) ? idx : (short)1);

        private short ResolveCardIdxAt(CardLocation loc)
        {
            var c = SafeGetCard(loc);
            return c == null || string.IsNullOrEmpty(c.CardId) ? (short)0 : GetCardIndex(c.CardId);
        }

        private CardStatus SafeGetCard(CardLocation loc)
        {
            if (loc == null) return null;
            var row = Data.GetRow(loc.RowPosition);
            return (row != null && loc.CardIndex >= 0 && loc.CardIndex < row.Count) ? row[loc.CardIndex] : null;
        }

        private static short ToTargetRowId(RowPosition rp) => rp switch
        {
            RowPosition.MyRow1 => 1, RowPosition.MyRow2 => 2, RowPosition.MyRow3 => 3,
            RowPosition.EnemyRow1 => 4, RowPosition.EnemyRow2 => 5, RowPosition.EnemyRow3 => 6,
            _ => 0,
        };

        private static bool IsEnemyZone(RowPosition rp) =>
            rp == RowPosition.EnemyRow1 || rp == RowPosition.EnemyRow2 || rp == RowPosition.EnemyRow3 ||
            rp == RowPosition.EnemyHand || rp == RowPosition.EnemyLeader || rp == RowPosition.EnemyCemetery;

        private void GetRowStats(RowPosition rp, out float pts, out int cnt, out float haz, out float wea, out float maxUnit)
        {
            pts = 0; cnt = 0; haz = 0; wea = 0; maxUnit = 0;
            int idx = rp switch
            {
                RowPosition.MyRow1 or RowPosition.EnemyRow1 => 0,
                RowPosition.MyRow2 or RowPosition.EnemyRow2 => 1,
                RowPosition.MyRow3 or RowPosition.EnemyRow3 => 2,
                _ => -1,
            };
            if (idx < 0) return;
            bool enemy = IsEnemyZone(rp);
            var row = enemy ? Data.EnemyPlace[idx] : Data.MyPlace[idx];
            var st = enemy ? Data.EnemyRowStatus[idx] : Data.MyRowStatus[idx];
            pts = enemy ? (idx == 0 ? Data.EnemyRow1Point : idx == 1 ? Data.EnemyRow2Point : Data.EnemyRow3Point)
                        : (idx == 0 ? Data.MyRow1Point : idx == 1 ? Data.MyRow2Point : Data.MyRow3Point);
            cnt = row.Count;
            haz = WeatherSign(st);
            wea = (int)st / 12f;
            foreach (var c in row)
                if (c != null && (!enemy || (!c.Conceal && !c.IsCardBack)))
                    maxUnit = MathF.Max(maxUnit, c.Strength + c.HealthStatus);
        }

        private static float WeatherSign(RowStatus status) => status switch
        {
            RowStatus.None => 0f,
            RowStatus.GoldenFroth or RowStatus.FullMoon => -1f,
            _ => 1f,
        };

        private static short ClassifyMenuTitle(string title)
        {
            if (string.IsNullOrEmpty(title)) return 0;
            if (title.Contains("后手价值")) return 1;
            if (title.Contains("生成")) return 2;
            if (title.Contains("打出")) return 3;
            if (title.Contains("复活")) return 4;
            if (title.Contains("揭示")) return 5;
            if (title.Contains("抽取") || title.Contains("抽")) return 6;
            if (title.Contains("放回")) return 7;
            if (title.Contains("弃")) return 8;
            if (title.Contains("交换") || title.Contains("调度")) return 9;
            if (title.Contains("吞噬")) return 10;
            if (title.Contains("摧毁") || title.Contains("放逐")) return 11;
            return (short)(12 + (Fnv1a(title) % 52));
        }

        private static short ComputeMenuModeHash(CardStatus card, bool isCoinBid)
        {
            if (card == null || card.IsCardBack) return 0;
            if (isCoinBid) return (short)Math.Clamp(card.Strength + 10, 1, 255);
            if (string.IsNullOrEmpty(card.CardId) || !GwentMap.CardMap.TryGetValue(card.CardId, out var baseInfo)) return 0;
            if (string.Equals(card.Info, baseInfo.Info, StringComparison.Ordinal) &&
                string.Equals(card.Name, baseInfo.Name, StringComparison.Ordinal)) return 0;
            return (short)(1 + (Fnv1a((card.Name ?? "") + "|" + (card.Info ?? "")) % 255));
        }

        private static uint Fnv1a(string s)
        {
            uint h = 2166136261u;
            foreach (char c in s) { h ^= c; h *= 16777619u; }
            return h;
        }

        private async Task EmergencyFallbackAsync(Operation<ServerOperationType> op)
        {
            var args = op.Arguments.ToArray();
            switch (op.OperationType)
            {
                case ServerOperationType.GetDragOrPass:
                    await SendAsync(Operation.Create(UserOperationType.RoundOperate, new RoundInfo { IsPass = true }));
                    break;
                case ServerOperationType.GetMulliganInfo:
                    await SendAsync(Operation.Create(UserOperationType.MulliganInfo, -1));
                    break;
                case ServerOperationType.SelectPlaceCards:
                {
                    var info = args[0].ToType<PlaceSelectCardsInfo>();
                    await SendAsync(Operation.Create(UserOperationType.SelectPlaceCardsInfo, info.CanSelect.CardsPartToLocation().Take(info.SelectCount).ToList()));
                    break;
                }
                case ServerOperationType.SelectMenuCards:
                {
                    var info = args[0].ToType<MenuSelectCardInfo>();
                    await SendAsync(Operation.Create(UserOperationType.SelectMenuCardsInfo, Enumerable.Range(0, Math.Min(info.SelectCount, info.SelectList.Count)).ToList()));
                    break;
                }
                case ServerOperationType.SelectRow:
                {
                    var rows = args[1].ToType<IList<RowPosition>>();
                    await SendAsync(Operation.Create(UserOperationType.SelectRowInfo, rows.Count > 0 ? rows[0] : RowPosition.Banish));
                    break;
                }
                case ServerOperationType.PlayCard:
                    await SendAsync(Operation.Create(UserOperationType.PlayCardInfo, new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 }));
                    break;
            }
        }

        public override void GetMulliganInfo(Action<Operation<UserOperationType>> send) => send(Operation.Create(UserOperationType.MulliganInfo, -1));
        public override void GetPlayerDrag(Action<Operation<UserOperationType>> send) => send(Operation.Create(UserOperationType.RoundOperate, GetPassPlay()));
        public override void SelectMenuCards(MenuSelectCardInfo info, Action<Operation<UserOperationType>> send) => send(Operation.Create(UserOperationType.SelectMenuCardsInfo, new List<int>()));
        public override void SelectPlaceCards(PlaceSelectCardsInfo info, Action<Operation<UserOperationType>> send) => send(Operation.Create(UserOperationType.SelectPlaceCardsInfo, new List<CardLocation>()));
        public override void SelectRow(CardLocation selectCard, IList<RowPosition> rowPart, Action<Operation<UserOperationType>> send) => send(Operation.Create(UserOperationType.SelectRowInfo, rowPart.FirstOrDefault()));
        public override void PlayCard(CardLocation location, Action<Operation<UserOperationType>> send) => send(Operation.Create(UserOperationType.PlayCardInfo, new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 }));

        private sealed class TokenBuilder
        {
            private const int Cap = 160;
            public readonly List<short> Ints = new List<short>(64 * 6);
            public readonly List<float> Floats = new List<float>(64 * 20);
            private readonly Dictionary<(RowPosition, int), int> _locMap = new Dictionary<(RowPosition, int), int>();
            public int Count { get; private set; }

            public int GetTokenIndex(RowPosition rp, int idx) => _locMap.TryGetValue((rp, idx), out var v) ? v : -1;

            public int AddLocatedCard(CardStatus card, RowPosition rp, int cardIdx, short zoneId,
                float posNorm, bool isSel, bool isAlr, bool isTrg, bool maskHidden)
            {
                int idx = AddCardToken(card, zoneId, posNorm, isSel, isAlr, isTrg, maskHidden, 0);
                if (idx >= 0) _locMap[(rp, cardIdx)] = idx;
                return idx;
            }

            public int AddCardToken(CardStatus card, short zoneId, float posNorm,
                bool isSel, bool isAlr, bool isTrg, bool maskHidden, short modeHash)
            {
                if (Count >= Cap) return -1;
                int idx = Count++;
                short cIdx = 1, fac = 0, grp = 0, typ = 0;
                float curPow = 0, baseStr = 0, hpStat = 0, armor = 0, cd = 0, isCd = 0, crew = 0;
                float locked = 0, spying = 0, resil = 0, shield = 0, doomed = 0, immune = 0, conceal = 0, reveal = 0, dwSpy = 0;

                if (card != null && !maskHidden && !string.IsNullOrEmpty(card.CardId))
                {
                    cIdx = GetCardIndex(card.CardId);
                    fac = (short)Math.Clamp((int)card.Faction, 0, 7);
                    grp = (short)Math.Clamp((int)card.Group, 0, 5);
                    typ = (short)Math.Clamp((int)card.Type, 0, 3);
                    baseStr = Math.Clamp(card.Strength / 20f, -1f, 5f);
                    hpStat = Math.Clamp(card.HealthStatus / 20f, -3f, 5f);
                    curPow = Math.Clamp((card.Strength + card.HealthStatus) / 20f, -2f, 6f);
                    armor = Math.Clamp(card.Armor / 10f, 0f, 5f);
                    cd = Math.Clamp(card.Countdown / 5f, 0f, 4f);
                    isCd = card.IsCountdown ? 1f : 0f;
                    crew = Math.Clamp(card.CrewCount / 3f, 0f, 3f);
                    locked = card.IsLock ? 1f : 0f;
                    spying = card.IsSpying ? 1f : 0f;
                    resil = card.IsResilience ? 1f : 0f;
                    shield = card.IsShield ? 1f : 0f;
                    doomed = card.IsDoomed ? 1f : 0f;
                    immune = card.IsImmue ? 1f : 0f;
                    conceal = card.Conceal ? 1f : 0f;
                    reveal = card.IsReveal ? 1f : 0f;
                    if (GwentMap.CardMap.TryGetValue(card.CardId, out var gi))
                    {
                        if (gi.CardUseInfo == CardUseInfo.EnemyRow) dwSpy += 0.5f;
                        if (gi.HideTags != null && gi.HideTags.Contains(HideTag.Deathwish)) dwSpy += 0.5f;
                    }
                }
                else if (card != null)
                {
                    conceal = (card.Conceal || card.IsCardBack) ? 1f : 0f;
                    fac = (short)Math.Clamp((int)card.DeckFaction, 0, 7);
                }

                Ints.Add(cIdx); Ints.Add(zoneId); Ints.Add(fac); Ints.Add(grp); Ints.Add(typ); Ints.Add(modeHash);
                Floats.Add(curPow); Floats.Add(baseStr); Floats.Add(hpStat); Floats.Add(armor); Floats.Add(cd);
                Floats.Add(isCd); Floats.Add(crew); Floats.Add(locked); Floats.Add(spying); Floats.Add(resil);
                Floats.Add(shield); Floats.Add(doomed); Floats.Add(immune); Floats.Add(conceal); Floats.Add(reveal);
                Floats.Add(posNorm); Floats.Add(isSel ? 1f : 0f); Floats.Add(isAlr ? 1f : 0f); Floats.Add(isTrg ? 1f : 0f); Floats.Add(dwSpy);
                return idx;
            }
        }
    }
}
