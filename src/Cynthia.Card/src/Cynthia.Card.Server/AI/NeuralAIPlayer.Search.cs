using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Cynthia.Card.Server.AI.V3;

namespace Cynthia.Card.Server
{
    public sealed partial class NeuralAIPlayer
    {
        private int _liveFallbackCount;
        private int _liveSearchDecisions;
        private int _liveGatedSkips;
        private int _liveChangedFromGreedy;
        private int _liveRolloutOk;
        private int _liveRolloutFail;
        private readonly List<double> _liveTurnLatenciesMs = new List<double>();

        public int LiveFallbackCount => Volatile.Read(ref _liveFallbackCount);
        public int LiveSearchDecisions => Volatile.Read(ref _liveSearchDecisions);
        public int LiveGatedSkips => Volatile.Read(ref _liveGatedSkips);
        public int LiveChangedFromGreedy => Volatile.Read(ref _liveChangedFromGreedy);
        public int LiveRolloutOk => Volatile.Read(ref _liveRolloutOk);
        public int LiveRolloutFail => Volatile.Read(ref _liveRolloutFail);

        public double[] GetLiveTurnLatenciesMs()
        {
            lock (_liveTurnLatenciesMs) return _liveTurnLatenciesMs.ToArray();
        }

        private void RecordLiveTurnLatency(double ms)
        {
            lock (_liveTurnLatenciesMs) _liveTurnLatenciesMs.Add(ms);
        }

        private enum SearchMode
        {
            Off = 0,   // Raw single-action argmax (pure u1010)
            M0 = 1,    // Zero-cost card-marginalized decoding (+32 Elo, 0ms)
            R3 = 2,    // M0 in R1/R2 + exact-to-GameEnd Monte Carlo in R3
            Full = 3,  // S2 (Default): M0 + 2-ply fair lookahead in R1/R2 + exact-to-GameEnd in R3
        }

        private sealed class RolloutState
        {
            public GwentServerGame ForkGame;
            public int MySeat;
            public int StartRound;
            public RoundInfo RootAction;
            public int MinPlies;
            public int MaxPlies;
            public bool StopAtRoundEnd;
            public bool RequireRound3Leaf;
            public int PliesCompleted;
            public bool ReachedLeaf;
            public float LeafValue;
            public int FallbackCount;
        }

        private readonly struct RootCandidate
        {
            public readonly int ActIdx;
            public readonly double PriorProb;
            public RootCandidate(int actIdx, double priorProb)
            {
                ActIdx = actIdx;
                PriorProb = priorProb;
            }
        }

        private static SearchMode ParseSearchMode(string raw)
        {
            if (string.IsNullOrWhiteSpace(raw)) return SearchMode.Full;
            return raw.Trim().ToLowerInvariant() switch
            {
                "0" or "off" or "none" or "false" => SearchMode.Off,
                "m0" or "marginal" => SearchMode.M0,
                "r3" or "endgame" => SearchMode.R3,
                _ => SearchMode.Full,
            };
        }

        private bool HasMyConcealedAmbush()
        {
            if (Data?.MyPlace == null) return false;
            for (int r = 0; r < Data.MyPlace.Length; r++)
            {
                var row = Data.MyPlace[r];
                if (row == null) continue;
                for (int i = 0; i < row.Count; i++)
                {
                    if (row[i] != null && row[i].Conceal)
                        return true;
                }
            }
            return false;
        }

        private bool IsMustWinPassSuicidal(List<RoundInfo> actions)
        {
            if (actions == null || actions.Count <= 1 || Data == null) return false;
            if (Data.EnemyWinCount < 1 || !Data.IsEnemyPlayerPass) return false;
            int myPts = Data.MyRow1Point + Data.MyRow2Point + Data.MyRow3Point;
            int enPts = Data.EnemyRow1Point + Data.EnemyRow2Point + Data.EnemyRow3Point;
            if (myPts > enPts || (myPts == enPts && Data.MyWinCount >= 1)) return false;
            if (HasMyConcealedAmbush()) return false;
            for (int i = 0; i < actions.Count; i++)
            {
                if (!actions[i].IsPass) return true;
            }
            return false;
        }

        private static int ArgmaxFiltered(float[] logits, List<RoundInfo> actions, bool allowPass)
        {
            int best = -1;
            float bestVal = float.NegativeInfinity;
            for (int i = 0; i < logits.Length; i++)
            {
                if (!allowPass && actions[i].IsPass) continue;
                if (logits[i] > bestVal) { bestVal = logits[i]; best = i; }
            }
            return best >= 0 ? best : 0;
        }

        private async Task<int> ChooseLivePlayOrPassAsync(
            TokenBuilder builder,
            List<RoundInfo> actions,
            List<short> actInts,
            List<float> actFloats)
        {
            if (actions.Count <= 1) return 0;

            var (logits, _) = Infer(builder, 0, 0, 0, 1, false, 0, false, actions.Count, actInts, actFloats);
            bool forbidPass = IsMustWinPassSuicidal(actions);
            int rawGreedy = ArgmaxFiltered(logits, actions, allowPass: !forbidPass);

            if (_searchMode == SearchMode.Off)
                return rawGreedy;

            var probs = Softmax(logits);
            int myPts = Data.MyRow1Point + Data.MyRow2Point + Data.MyRow3Point;
            int enPts = Data.EnemyRow1Point + Data.EnemyRow2Point + Data.EnemyRow3Point;
            bool isR2DryPass = _smallRound == 2 && Data.IsEnemyPlayerPass && Data.EnemyWinCount >= 1 && myPts == 0 && enPts == 0;
            bool isR2MustCatchup = forbidPass && _smallRound == 2;

            // On R2 0-0 dry-pass after losing R1, evaluate all distinct cards in hand (do not prune unfamiliar tokens)
            // and align every candidate's rollout leaf to Round 3 start so 1-card plays and 2-card spies compare fairly.
            int topK = isR2DryPass ? 16 : 8;
            var (candidates, topCardProb) = BuildCardCandidates(logits, probs, actions, topK, allowPass: !forbidPass, allowMultiSlot: true);
            int cardGreedy = candidates.Count > 0 ? candidates[0].ActIdx : rawGreedy;

            if (_searchMode == SearchMode.M0 || _liveGame == null || candidates.Count <= 1)
                return cardGreedy;

            if (_searchMode == SearchMode.R3 && _smallRound < 3 && !isR2DryPass && !isR2MustCatchup)
                return cardGreedy;

            // S2 confidence skip gate (g=0.98) — never skip if greedy is a trailing Pass in must-win R2/R3
            bool greedyIsTrailingPass = cardGreedy >= 0 && cardGreedy < actions.Count &&
                                        actions[cardGreedy].IsPass &&
                                        (_smallRound >= 3 || Data.EnemyWinCount >= 1) &&
                                        myPts <= enPts;
            if (!isR2DryPass && !forbidPass && !greedyIsTrailingPass && topCardProb >= 0.98)
            {
                Interlocked.Increment(ref _liveGatedSkips);
                return cardGreedy;
            }

            GwentServerGame.SearchSnapshot snapshot;
            try
            {
                snapshot = _liveGame.CaptureSearchSnapshot();
                if (snapshot == null) return cardGreedy;
            }
            catch
            {
                return cardGreedy;
            }

            Interlocked.Increment(ref _liveSearchDecisions);

            int mySeat = snapshot.ActiveSeat;
            bool oppPassedR12 = snapshot.SmallRound < 3 && Data.IsEnemyPlayerPass && !isR2DryPass;
            int minPlies = snapshot.SmallRound >= 3 ? 14 : (oppPassedR12 ? 8 : 2);
            int maxPlies = Math.Max(minPlies, snapshot.SmallRound >= 3 ? 16 : 12);
            bool stopAtRoundEnd = oppPassedR12;
            int worlds = (isR2DryPass || isR2MustCatchup || _searchMode == SearchMode.R3) ? 10 : 8;
            float priorWeight = isR2DryPass
                ? 0.005f
                : (snapshot.SmallRound == 1 ? 0.07f : (snapshot.SmallRound == 2 ? 0.04f : 0.015f));
            double minPriorFloor = isR2DryPass ? 0.02 : 1e-6;
            int branchParallel = Math.Clamp(Environment.ProcessorCount, 1, 8);

            // Common Random Numbers (CRN): identical determinized world seeds shared across all K candidates
            long seq = Interlocked.Increment(ref _searchSeq);
            int baseSeed = Environment.TickCount ^ unchecked((int)(seq * 1103515245));
            var worldSeeds = new int[worlds];
            for (int w = 0; w < worlds; w++)
                worldSeeds[w] = HashCode.Combine(baseSeed, mySeat, seq, w);

            int K = candidates.Count;
            var okWorld = new bool[K, worlds];
            var valWorld = new float[K, worlds];
            using var sem = new SemaphoreSlim(branchParallel);
            var jobs = new List<Task>(K * worlds);

            for (int ci = 0; ci < K; ci++)
            {
                int localCi = ci;
                var rootAction = CloneRoundInfo(actions[candidates[ci].ActIdx]);
                for (int w = 0; w < worlds; w++)
                {
                    int localW = w;
                    int wSeed = worldSeeds[w];
                    jobs.Add(Task.Run(async () =>
                    {
                        await sem.WaitAsync();
                        try
                        {
                            var (ok, val) = await RunRolloutAsync(
                                snapshot, mySeat, rootAction, wSeed, minPlies, maxPlies,
                                requireRound3Leaf: isR2DryPass || isR2MustCatchup,
                                stopAtRoundEnd: stopAtRoundEnd);
                            if (ok)
                            {
                                Interlocked.Increment(ref _liveRolloutOk);
                                okWorld[localCi, localW] = true;
                                valWorld[localCi, localW] = val;
                            }
                            else
                            {
                                Interlocked.Increment(ref _liveRolloutFail);
                            }
                        }
                        finally
                        {
                            sem.Release();
                        }
                    }));
                }
            }
            await Task.WhenAll(jobs);

            int pickedCrn = PickBestCrnCandidate(candidates, okWorld, valWorld, worlds, priorWeight, minPriorFloor, cardGreedy);
            if (pickedCrn != rawGreedy) Interlocked.Increment(ref _liveChangedFromGreedy);
            return pickedCrn;
        }

        private async Task<int> ChooseLivePlayOrPassV2Async(
            EncodedDecision rootEnc,
            List<RoundInfo> actions)
        {
            if (actions.Count <= 1) return 0;

            var (logits, _, beliefHand, beliefDeck) = InferV2(rootEnc, wantBelief: _modelMeta.HasBeliefHead && _searchMode != SearchMode.Full);
            bool forbidPass = IsMustWinPassSuicidal(actions);
            int rawGreedy = ArgmaxFiltered(logits, actions, allowPass: !forbidPass);

            if (_searchMode == SearchMode.Off)
                return rawGreedy;

            var probs = Softmax(logits);
            int myPts = Data.MyRow1Point + Data.MyRow2Point + Data.MyRow3Point;
            int enPts = Data.EnemyRow1Point + Data.EnemyRow2Point + Data.EnemyRow3Point;
            bool isR2DryPass = _smallRound == 2 && Data.IsEnemyPlayerPass && Data.EnemyWinCount >= 1 && myPts == 0 && enPts == 0;
            bool isR2MustCatchup = forbidPass && _smallRound == 2;

            int topK = isR2DryPass ? 16 : 8;
            var (candidates, topCardProb) = BuildCardCandidates(logits, probs, actions, topK, allowPass: !forbidPass, allowMultiSlot: true);
            int cardGreedy = candidates.Count > 0 ? candidates[0].ActIdx : rawGreedy;

            if (_searchMode == SearchMode.M0 || _liveGame == null || candidates.Count <= 1)
                return cardGreedy;

            if (_searchMode == SearchMode.R3 && _smallRound < 3 && !isR2DryPass && !isR2MustCatchup)
                return cardGreedy;

            // S2 confidence skip gate (g=0.98) — never skip if greedy is a trailing Pass in must-win R2/R3
            bool greedyIsTrailingPass = cardGreedy >= 0 && cardGreedy < actions.Count &&
                                        actions[cardGreedy].IsPass &&
                                        (_smallRound >= 3 || Data.EnemyWinCount >= 1) &&
                                        myPts <= enPts;
            if (!isR2DryPass && !forbidPass && !greedyIsTrailingPass && topCardProb >= 0.98)
            {
                Interlocked.Increment(ref _liveGatedSkips);
                return cardGreedy;
            }

            GwentServerGame.SearchSnapshot snapshot;
            try
            {
                snapshot = _liveGame.CaptureSearchSnapshot();
                if (snapshot == null) return cardGreedy;
            }
            catch
            {
                return cardGreedy;
            }

            Interlocked.Increment(ref _liveSearchDecisions);

            // S2 uses belief=0 (no belief head weighting) in SearchMode.Full
            Dictionary<string, float> beliefHandMap = null;
            Dictionary<string, float> beliefDeckMap = null;
            if (_searchMode != SearchMode.Full && _modelMeta.HasBeliefHead && beliefHand != null && beliefDeck != null)
            {
                var idList = CardVocab.Instance.IdList;
                int n = Math.Min(idList.Count, Math.Min(beliefHand.Length, beliefDeck.Length));
                beliefHandMap = new Dictionary<string, float>(n, StringComparer.Ordinal);
                beliefDeckMap = new Dictionary<string, float>(n, StringComparer.Ordinal);
                // H4 fix: populate ALL vocab entries (do NOT skip <= 1e-4f, otherwise SampleFairEnemyCardsWithBelief falls back to 0.01f = 100x inversion!)
                for (int i = 2; i < n; i++)
                {
                    beliefHandMap[idList[i]] = beliefHand[i];
                    beliefDeckMap[idList[i]] = beliefDeck[i];
                }
            }

            int mySeat = snapshot.ActiveSeat;
            bool oppPassedR12 = snapshot.SmallRound < 3 && Data.IsEnemyPlayerPass && !isR2DryPass;
            int minPlies = snapshot.SmallRound >= 3 ? 14 : (oppPassedR12 ? 8 : 2);
            int maxPlies = Math.Max(minPlies, snapshot.SmallRound >= 3 ? 16 : 12);
            bool stopAtRoundEnd = oppPassedR12;
            int worlds = (isR2DryPass || isR2MustCatchup || _searchMode == SearchMode.R3) ? 10 : 8;
            float priorWeight = isR2DryPass
                ? 0.005f
                : (snapshot.SmallRound == 1 ? 0.07f : (snapshot.SmallRound == 2 ? 0.04f : 0.015f));
            double minPriorFloor = isR2DryPass ? 0.02 : 1e-6;
            int branchParallel = Math.Clamp(Environment.ProcessorCount, 1, 8);

            long seq = Interlocked.Increment(ref _searchSeq);
            int baseSeed = Environment.TickCount ^ unchecked((int)(seq * 1103515245));
            var worldSeeds = new int[worlds];
            for (int w = 0; w < worlds; w++)
                worldSeeds[w] = HashCode.Combine(baseSeed, mySeat, seq, w);

            int K = candidates.Count;
            var okWorld = new bool[K, worlds];
            var valWorld = new float[K, worlds];
            using var sem = new SemaphoreSlim(branchParallel);
            var jobs = new List<Task>(K * worlds);

            for (int ci = 0; ci < K; ci++)
            {
                int localCi = ci;
                var rootAction = CloneRoundInfo(actions[candidates[ci].ActIdx]);
                for (int w = 0; w < worlds; w++)
                {
                    int localW = w;
                    int wSeed = worldSeeds[w];
                    bool useBelW = beliefHandMap != null && (w % 2 == 0);
                    jobs.Add(Task.Run(async () =>
                    {
                        await sem.WaitAsync();
                        try
                        {
                            var (ok, val) = await RunRolloutAsync(
                                snapshot, mySeat, rootAction, wSeed, minPlies, maxPlies,
                                requireRound3Leaf: isR2DryPass || isR2MustCatchup,
                                stopAtRoundEnd: stopAtRoundEnd,
                                enemyHandBelief: useBelW ? beliefHandMap : null,
                                enemyDeckBelief: useBelW ? beliefDeckMap : null);
                            if (ok)
                            {
                                Interlocked.Increment(ref _liveRolloutOk);
                                okWorld[localCi, localW] = true;
                                valWorld[localCi, localW] = val;
                            }
                            else
                            {
                                Interlocked.Increment(ref _liveRolloutFail);
                            }
                        }
                        finally
                        {
                            sem.Release();
                        }
                    }));
                }
            }
            await Task.WhenAll(jobs);

            int pickedCrn = PickBestCrnCandidate(candidates, okWorld, valWorld, worlds, priorWeight, minPriorFloor, cardGreedy);
            if (pickedCrn != rawGreedy) Interlocked.Increment(ref _liveChangedFromGreedy);
            return pickedCrn;
        }

        private async Task HandleRolloutDragOrPassV2Async(
            EncodedDecision enc,
            List<RoundInfo> actions)
        {
            if (_rollout.PliesCompleted == 0)
            {
                _rollout.PliesCompleted = 1;
                var chosen = _rollout.RootAction;
                RecordMenuTriggerFromMove(chosen);
                if (!chosen.IsPass && chosen.HandCardIndex == -1) Data.IsMyLeader = false;
                await SendAsync(Operation.Create(UserOperationType.RoundOperate, chosen));
                return;
            }

            bool depthReached = _rollout.StopAtRoundEnd
                ? (_smallRound > _rollout.StartRound || _rollout.PliesCompleted >= _rollout.MinPlies)
                : (_rollout.PliesCompleted >= _rollout.MinPlies);
            bool roundReached = !_rollout.RequireRound3Leaf || _smallRound >= 3 || _rollout.PliesCompleted >= _rollout.MaxPlies;
            bool seatAligned = _rolloutSeatId == _rollout.MySeat || _rollout.PliesCompleted >= _rollout.MaxPlies;
            if (depthReached && roundReached && seatAligned)
            {
                var (_, pubVal, _, _) = InferV2(enc, wantBelief: false);
                _rollout.LeafValue = (_rolloutSeatId == _rollout.MySeat) ? pubVal : -pubVal;
                _rollout.ReachedLeaf = true;
                _rollout.ForkGame.StopSearchSimulation();
                await SendAsync(Operation.Create(UserOperationType.RoundOperate, new RoundInfo { IsPass = true }));
                return;
            }

            _rollout.PliesCompleted++;
            bool forbidPass = IsMustWinPassSuicidal(actions);
            int idx = actions.Count <= 1 ? 0 : ArgmaxFiltered(InferV2(enc, wantBelief: false).Logits, actions, allowPass: !forbidPass);
            var move = actions[idx];
            RecordMenuTriggerFromMove(move);
            if (!move.IsPass && move.HandCardIndex == -1) Data.IsMyLeader = false;
            await SendAsync(Operation.Create(UserOperationType.RoundOperate, move));
        }

        private static int PickBestCrnCandidate(
            List<RootCandidate> candidates,
            bool[,] okWorld,
            float[,] valWorld,
            int worlds,
            float priorWeight,
            double minPriorFloor,
            int fallbackIdx)
        {
            int K = candidates.Count;
            if (K <= 0) return fallbackIdx;

            int minCommonReq = Math.Max(1, (worlds + 1) / 2);
            var cnt = new int[K];
            int maxCnt = 0;
            for (int ci = 0; ci < K; ci++)
            {
                int c = 0;
                for (int w = 0; w < worlds; w++) if (okWorld[ci, w]) c++;
                cnt[ci] = c;
                if (c > maxCnt) maxCnt = c;
            }
            if (maxCnt <= 0) return fallbackIdx;

            double EvalCommonSubset(List<int> subset, int ci, out int commonCnt)
            {
                double commonSum = 0.0;
                commonCnt = 0;
                for (int w = 0; w < worlds; w++)
                {
                    bool allOk = true;
                    for (int s = 0; s < subset.Count; s++)
                    {
                        if (!okWorld[subset[s], w]) { allOk = false; break; }
                    }
                    if (allOk)
                    {
                        commonSum += valWorld[ci, w];
                        commonCnt++;
                    }
                }
                return commonCnt > 0 ? commonSum / commonCnt : 0.0;
            }

            // 1. Exact all-candidate common worlds when healthy
            var allIdx = new List<int>(K);
            for (int ci = 0; ci < K; ci++) allIdx.Add(ci);
            EvalCommonSubset(allIdx, 0, out int allCommonCnt);
            if (allCommonCnt >= minCommonReq)
            {
                int chosenIdx = fallbackIdx;
                double bestScore = double.NegativeInfinity;
                for (int ci = 0; ci < K; ci++)
                {
                    double rawQ = EvalCommonSubset(allIdx, ci, out int usedW);
                    if (usedW <= 0) continue;
                    double score = rawQ + priorWeight * Math.Log(Math.Max(minPriorFloor, candidates[ci].PriorProb));
                    if (score > bestScore) { bestScore = score; chosenIdx = candidates[ci].ActIdx; }
                }
                return chosenIdx;
            }

            // 2. Partial-failure resilience: restrict to healthy candidates first (never let 1 failing low-prior cand discard good worlds)
            int healthyThresh = Math.Max(1, (maxCnt + 1) / 2);
            var healthy = new List<int>(K);
            for (int ci = 0; ci < K; ci++)
                if (cnt[ci] >= healthyThresh) healthy.Add(ci);

            EvalCommonSubset(healthy, healthy[0], out int healthyCommonCnt);
            if (healthyCommonCnt >= 1)
            {
                int chosenIdx = fallbackIdx;
                double bestScore = double.NegativeInfinity;
                foreach (int ci in healthy)
                {
                    double rawQ = EvalCommonSubset(healthy, ci, out int usedW);
                    if (usedW <= 0) continue;
                    double score = rawQ + priorWeight * Math.Log(Math.Max(minPriorFloor, candidates[ci].PriorProb));
                    if (score > bestScore) { bestScore = score; chosenIdx = candidates[ci].ActIdx; }
                }
                return chosenIdx;
            }

            // 3. Pairwise CRN delta vs healthiest highest-prior anchor (never mixes incomparable world subsets)
            int anchor = healthy[0];
            for (int i = 1; i < healthy.Count; i++)
            {
                int ci = healthy[i];
                if (cnt[ci] > cnt[anchor] || (cnt[ci] == cnt[anchor] && candidates[ci].PriorProb > candidates[anchor].PriorProb))
                    anchor = ci;
            }
            int bestIdx = candidates[anchor].ActIdx;
            double bestPairScore = priorWeight * Math.Log(Math.Max(minPriorFloor, candidates[anchor].PriorProb));
            foreach (int ci in healthy)
            {
                if (ci == anchor) continue;
                double dSum = 0.0;
                int dCnt = 0;
                for (int w = 0; w < worlds; w++)
                {
                    if (okWorld[ci, w] && okWorld[anchor, w])
                    {
                        dSum += valWorld[ci, w] - valWorld[anchor, w];
                        dCnt++;
                    }
                }
                if (dCnt <= 0) continue;
                double score = (dSum / dCnt) + priorWeight * Math.Log(Math.Max(minPriorFloor, candidates[ci].PriorProb));
                if (score > bestPairScore) { bestPairScore = score; bestIdx = candidates[ci].ActIdx; }
            }
            return bestIdx;
        }

        private static void ReconstructPublicObsForOtherSeat(
            IReadOnlyList<PublicTurnEvent> history,
            int otherSeat,
            int currentRound,
            out int otherTurnInRound,
            out string otherEnemyLastPlay,
            out string otherEnemyPrevPlay)
        {
            otherTurnInRound = 0;
            otherEnemyLastPlay = null;
            otherEnemyPrevPlay = null;
            if (history == null) return;
            int mySeat = 1 - otherSeat;
            for (int i = 0; i < history.Count; i++)
            {
                var ev = history[i];
                if (ev.Round == currentRound && ev.ActorSeat == otherSeat &&
                    (ev.Kind == PublicEventKind.PlayCard || ev.Kind == PublicEventKind.PlayLeader ||
                     ev.Kind == PublicEventKind.Discard || ev.Kind == PublicEventKind.Pass ||
                     ev.Kind == PublicEventKind.ConcealedPlay))
                {
                    otherTurnInRound++;
                }
                if (ev.ActorSeat == mySeat && !string.IsNullOrEmpty(ev.CardId) &&
                    (ev.Kind == PublicEventKind.PlayCard || ev.Kind == PublicEventKind.PlayLeader || ev.Kind == PublicEventKind.PlayChain))
                {
                    if (!string.Equals(otherEnemyLastPlay, ev.CardId, StringComparison.Ordinal) ||
                        ev.Kind == PublicEventKind.PlayCard || ev.Kind == PublicEventKind.PlayLeader)
                    {
                        otherEnemyPrevPlay = otherEnemyLastPlay;
                        otherEnemyLastPlay = ev.CardId;
                    }
                }
            }
        }

        private async Task<(bool Ok, float Value)> RunRolloutAsync(
            GwentServerGame.SearchSnapshot snapshot,
            int mySeat,
            RoundInfo rootAction,
            int worldSeed,
            int minPlies,
            int maxPlies,
            bool requireRound3Leaf = false,
            bool stopAtRoundEnd = false,
            IReadOnlyDictionary<string, float> enemyHandBelief = null,
            IReadOnlyDictionary<string, float> enemyDeckBelief = null)
        {
            var state = new RolloutState
            {
                MySeat = mySeat,
                StartRound = snapshot.SmallRound,
                RootAction = rootAction,
                MinPlies = minPlies,
                MaxPlies = maxPlies,
                StopAtRoundEnd = stopAtRoundEnd,
                RequireRound3Leaf = requireRound3Leaf,
            };

            try
            {
                ReconstructPublicObsForOtherSeat(
                    snapshot.GetPublicHistory(), 1 - mySeat, snapshot.SmallRound,
                    out int otherTurnInRound, out string otherEnemyLastPlay, out string otherEnemyPrevPlay);
                var fac0 = snapshot.GetFaction(0);
                var fac1 = snapshot.GetFaction(1);
                float r1w0 = mySeat == 0 ? _r1WinnerMe : -_r1WinnerMe;
                float r1w1 = -r1w0;
                bool wf0 = mySeat == 0 ? _wentFirstThisRound : !_wentFirstThisRound;
                bool wf1 = !wf0;
                bool blue0 = mySeat == 0 ? _isBlueCoin : !_isBlueCoin;
                bool blue1 = !blue0;
                var p0 = new NeuralAIPlayer(
                    _session, _modelMeta, state, 0, fac0, fac1, snapshot.SmallRound,
                    mySeat == 0 ? _turnInRound : otherTurnInRound, _balancePoint,
                    isBlueCoin: blue0,
                    r1WinnerMe: r1w0, wentFirstThisRound: wf0,
                    enemyLastPlay: mySeat == 0 ? _enemyLastPlayedCardId : otherEnemyLastPlay,
                    enemyPrevPlay: mySeat == 0 ? _enemyPrevPlayedCardId : otherEnemyPrevPlay,
                    enBanG: mySeat == 0 ? _enemyBanishedGolds : _myBanishedGolds,
                    enBanS: mySeat == 0 ? _enemyBanishedSilvers : _myBanishedSilvers,
                    enBanC: mySeat == 0 ? _enemyBanishedCoppers : _myBanishedCoppers,
                    myBanG: mySeat == 0 ? _myBanishedGolds : _enemyBanishedGolds,
                    myBanS: mySeat == 0 ? _myBanishedSilvers : _enemyBanishedSilvers,
                    myBanC: mySeat == 0 ? _myBanishedCoppers : _enemyBanishedCoppers,
                    myLeaderCardId: mySeat == 0 ? _myLeaderCardId : _enemyLeaderCardId,
                    enemyLeaderCardId: mySeat == 0 ? _enemyLeaderCardId : _myLeaderCardId);
                var p1 = new NeuralAIPlayer(
                    _session, _modelMeta, state, 1, fac1, fac0, snapshot.SmallRound,
                    mySeat == 1 ? _turnInRound : otherTurnInRound, _balancePoint,
                    isBlueCoin: blue1,
                    r1WinnerMe: r1w1, wentFirstThisRound: wf1,
                    enemyLastPlay: mySeat == 1 ? _enemyLastPlayedCardId : otherEnemyLastPlay,
                    enemyPrevPlay: mySeat == 1 ? _enemyPrevPlayedCardId : otherEnemyPrevPlay,
                    enBanG: mySeat == 1 ? _enemyBanishedGolds : _myBanishedGolds,
                    enBanS: mySeat == 1 ? _enemyBanishedSilvers : _myBanishedSilvers,
                    enBanC: mySeat == 1 ? _enemyBanishedCoppers : _myBanishedCoppers,
                    myBanG: mySeat == 1 ? _myBanishedGolds : _enemyBanishedGolds,
                    myBanS: mySeat == 1 ? _myBanishedSilvers : _enemyBanishedSilvers,
                    myBanC: mySeat == 1 ? _myBanishedCoppers : _enemyBanishedCoppers,
                    myLeaderCardId: mySeat == 1 ? _myLeaderCardId : _enemyLeaderCardId,
                    enemyLeaderCardId: mySeat == 1 ? _enemyLeaderCardId : _myLeaderCardId);

                var fork = snapshot.ForkFair(
                    p0, p1, mySeat, new Random(worldSeed),
                    publicArchetypes: null,
                    enemyHandBelief: enemyHandBelief,
                    enemyDeckBelief: enemyDeckBelief,
                    beliefOddsDivisor: _modelMeta.BeliefOddsDivisor);
                state.ForkGame = fork;
                p0.AttachGame(fork);
                p1.AttachGame(fork);

                var playTask = fork.Play();
                var done = await Task.WhenAny(playTask, Task.Delay(5000));
                if (done != playTask)
                {
                    fork.StopSearchSimulation();
                    return (false, 0f);
                }
                await playTask;

                if (Volatile.Read(ref state.FallbackCount) > 0)
                    return (false, 0f);

                if (state.ReachedLeaf)
                    return (true, state.LeafValue);

                // Reached exact terminal GameEnd!
                // Bounded final-round point-margin tie-breaker (+-0.08 max, strictly preserving Win > Draw > Loss)
                // so saturated wins/losses still strictly maximize final-round point value.
                int wMy = fork.PlayersWinCount[mySeat];
                int wEn = fork.PlayersWinCount[1 - mySeat];
                float termVal = wMy > wEn ? 1f : (wEn > wMy ? -1f : 0f);
                int lastRound = Math.Clamp(fork.CurrentRoundCount - 1, 0, 2);
                int finalDiff = fork.PlayersRoundResult[lastRound][mySeat] - fork.PlayersRoundResult[lastRound][1 - mySeat];
                termVal += 0.08f * MathF.Tanh(finalDiff / 25f);
                return (true, termVal);
            }
            catch
            {
                return (false, 0f);
            }
        }

        private async Task HandleRolloutDragOrPassAsync(
            TokenBuilder builder,
            List<RoundInfo> actions,
            List<short> actInts,
            List<float> actFloats)
        {
            // Ply 0: force root candidate action on mySeat
            if (_rollout.PliesCompleted == 0)
            {
                _rollout.PliesCompleted = 1;
                var chosen = _rollout.RootAction;
                RecordMenuTriggerFromMove(chosen);
                if (!chosen.IsPass && chosen.HandCardIndex == -1) Data.IsMyLeader = false;
                await SendAsync(Operation.Create(UserOperationType.RoundOperate, chosen));
                return;
            }

            // Leaf check: align to mySeat so +V_pub(my_view) sees my full remaining hand & deck.
            // On R2 must-win catchup after enemy pass, require reaching Round 3 so 1-card plays,
            // 2-card catchups (e.g. Cantarella + follow-up), and 0-pt bricks are compared apples-to-apples at R3 start!
            bool depthReached = _rollout.StopAtRoundEnd
                ? (_smallRound > _rollout.StartRound || _rollout.PliesCompleted >= _rollout.MinPlies)
                : (_rollout.PliesCompleted >= _rollout.MinPlies);
            bool roundReached = !_rollout.RequireRound3Leaf || _smallRound >= 3 || _rollout.PliesCompleted >= _rollout.MaxPlies;
            bool seatAligned = _rolloutSeatId == _rollout.MySeat || _rollout.PliesCompleted >= _rollout.MaxPlies;
            if (depthReached && roundReached && seatAligned)
            {
                var (_, pubVal) = Infer(builder, 0, 0, 0, 1, false, 0, false, actions.Count, actInts, actFloats);
                _rollout.LeafValue = (_rolloutSeatId == _rollout.MySeat) ? pubVal : -pubVal;
                _rollout.ReachedLeaf = true;
                _rollout.ForkGame.StopSearchSimulation();
                await SendAsync(Operation.Create(UserOperationType.RoundOperate, new RoundInfo { IsPass = true }));
                return;
            }

            // Intermediate rollout turn: greedy policy
            _rollout.PliesCompleted++;
            int idx;
            if (actions.Count <= 1)
            {
                idx = 0;
            }
            else
            {
                var (rlLogits, _) = Infer(builder, 0, 0, 0, 1, false, 0, false, actions.Count, actInts, actFloats);
                idx = ArgmaxFiltered(rlLogits, actions, allowPass: !IsMustWinPassSuicidal(actions));
            }
            var move = actions[idx];
            RecordMenuTriggerFromMove(move);
            if (!move.IsPass && move.HandCardIndex == -1) Data.IsMyLeader = false;
            await SendAsync(Operation.Create(UserOperationType.RoundOperate, move));
        }

        private (List<RootCandidate> Candidates, double TopCardProb) BuildCardCandidates(
            float[] logits,
            float[] probs,
            List<RoundInfo> actions,
            int topK,
            bool allowPass = true,
            bool allowMultiSlot = true)
        {
            var groups = new Dictionary<string, (int BestIdx, float BestLogit, int SecondIdx, float SecondLogit, double SumProb)>(StringComparer.Ordinal);
            for (int i = 0; i < actions.Count; i++)
            {
                var act = actions[i];
                if (!allowPass && act.IsPass) continue;
                string key;
                if (act.IsPass) key = "PASS";
                else if (act.HandCardIndex == -1) key = "LEADER";
                else if (Data?.MyHandCard != null && act.HandCardIndex >= 0 && act.HandCardIndex < Data.MyHandCard.Count)
                {
                    var c = Data.MyHandCard[act.HandCardIndex];
                    key = c != null
                        ? $"{c.CardId}|{c.Strength + c.HealthStatus}|{(c.IsShield ? 1 : 0)}|{(c.IsReveal ? 1 : 0)}"
                        : $"H{act.HandCardIndex}";
                }
                else key = $"H{act.HandCardIndex}";

                if (groups.TryGetValue(key, out var g))
                {
                    double newSum = g.SumProb + probs[i];
                    bool diffSlot = actions[i].CardLocation?.RowPosition != actions[g.BestIdx].CardLocation?.RowPosition ||
                                    actions[i].CardLocation?.CardIndex != actions[g.BestIdx].CardLocation?.CardIndex;
                    if (logits[i] > g.BestLogit)
                        groups[key] = diffSlot
                            ? (i, logits[i], g.BestIdx, g.BestLogit, newSum)
                            : (i, logits[i], g.SecondIdx, g.SecondLogit, newSum);
                    else if (logits[i] > g.SecondLogit && diffSlot)
                        groups[key] = (g.BestIdx, g.BestLogit, i, logits[i], newSum);
                    else
                        groups[key] = (g.BestIdx, g.BestLogit, g.SecondIdx, g.SecondLogit, newSum);
                }
                else
                {
                    groups[key] = (i, logits[i], -1, float.NegativeInfinity, probs[i]);
                }
            }

            var sorted = groups.Values.OrderByDescending(g => g.SumProb).ToList();
            double topCardProb = sorted.Count > 0 ? sorted[0].SumProb : 1.0;

            int limit = Math.Min(Math.Max(1, topK), sorted.Count);
            var picked = new List<RootCandidate>(limit + 2);
            bool pickedPass = false;
            for (int i = 0; i < sorted.Count && picked.Count < limit; i++)
            {
                var g = sorted[i];
                if (actions[g.BestIdx].IsPass) pickedPass = true;
                if (allowMultiSlot && i < 2 && g.SecondIdx >= 0 && !actions[g.BestIdx].IsPass && probs[g.SecondIdx] >= 0.12 * g.SumProb)
                {
                    double p1 = Math.Max(1e-6, probs[g.BestIdx]);
                    double p2 = Math.Max(1e-6, probs[g.SecondIdx]);
                    double frac1 = p1 / (p1 + p2);
                    picked.Add(new RootCandidate(g.BestIdx, g.SumProb * frac1));
                    picked.Add(new RootCandidate(g.SecondIdx, g.SumProb * (1.0 - frac1)));
                }
                else
                {
                    picked.Add(new RootCandidate(g.BestIdx, g.SumProb));
                }
            }
            if (allowPass && !pickedPass && groups.TryGetValue("PASS", out var pg))
            {
                if (picked.Count >= limit && limit > 1)
                    picked[picked.Count - 1] = new RootCandidate(pg.BestIdx, pg.SumProb);
                else
                    picked.Add(new RootCandidate(pg.BestIdx, pg.SumProb));
            }
            return (picked, topCardProb);
        }

        private static float[] Softmax(float[] logits)
        {
            float max = float.NegativeInfinity;
            for (int i = 0; i < logits.Length; i++) if (logits[i] > max) max = logits[i];
            double sum = 0;
            var p = new float[logits.Length];
            for (int i = 0; i < logits.Length; i++)
            {
                double e = Math.Exp(logits[i] - max);
                p[i] = (float)e;
                sum += e;
            }
            float inv = (float)(1.0 / Math.Max(1e-12, sum));
            for (int i = 0; i < p.Length; i++) p[i] *= inv;
            return p;
        }

        private static RoundInfo CloneRoundInfo(RoundInfo src) => new()
        {
            IsPass = src.IsPass,
            HandCardIndex = src.HandCardIndex,
            CardLocation = src.CardLocation == null ? null : new CardLocation(src.CardLocation.RowPosition, src.CardLocation.CardIndex),
        };
    }
}
