using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace Cynthia.Card.Server
{
    public sealed partial class NeuralAIPlayer
    {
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
            public RoundInfo RootAction;
            public int MinPlies;
            public int MaxPlies;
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

        private async Task<int> ChooseLivePlayOrPassAsync(
            TokenBuilder builder,
            List<RoundInfo> actions,
            List<short> actInts,
            List<float> actFloats)
        {
            if (actions.Count <= 1) return 0;

            var (logits, _) = Infer(builder, 0, 0, 0, 1, false, 0, false, actions.Count, actInts, actFloats);
            int rawGreedy = 0;
            float bestL = float.NegativeInfinity;
            for (int i = 0; i < logits.Length; i++)
            {
                if (logits[i] > bestL) { bestL = logits[i]; rawGreedy = i; }
            }

            if (_searchMode == SearchMode.Off)
                return rawGreedy;

            var probs = Softmax(logits);
            int myPts = Data.MyRow1Point + Data.MyRow2Point + Data.MyRow3Point;
            int enPts = Data.EnemyRow1Point + Data.EnemyRow2Point + Data.EnemyRow3Point;
            bool isR2DryPass = _smallRound == 2 && Data.IsEnemyPlayerPass && Data.EnemyWinCount >= 1 && myPts == 0 && enPts == 0;

            // On R2 0-0 dry-pass after losing R1, evaluate all distinct cards in hand (do not prune unfamiliar tokens)
            // and align every candidate's rollout leaf to Round 3 start so 1-card plays and 2-card spies compare fairly.
            int topK = isR2DryPass ? 16 : 6;
            var (candidates, topCardProb) = BuildCardCandidates(logits, probs, actions, topK);
            int cardGreedy = candidates.Count > 0 ? candidates[0].ActIdx : rawGreedy;

            if (_searchMode == SearchMode.M0 || _liveGame == null || candidates.Count <= 1)
                return cardGreedy;

            if (_searchMode == SearchMode.R3 && _smallRound < 3 && !isR2DryPass)
                return cardGreedy;

            // Confidence gate: skip search on obvious forced plays (92%+ card mass), except R2 0-0 dry-pass
            if (!isR2DryPass && topCardProb >= 0.92)
                return cardGreedy;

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

            int mySeat = snapshot.ActiveSeat;
            int minPlies = snapshot.SmallRound >= 3 ? 14 : 2;
            int maxPlies = snapshot.SmallRound >= 3 ? 16 : 12;
            int worlds = isR2DryPass ? 10 : ((_searchMode == SearchMode.R3) ? 10 : 6);
            float priorWeight = isR2DryPass ? 0.005f : ((_searchMode == SearchMode.R3) ? 0.05f : 0.04f);
            double minPriorFloor = isR2DryPass ? 0.02 : 1e-6;
            int branchParallel = Math.Clamp(Environment.ProcessorCount, 1, 8);

            // Common Random Numbers (CRN): identical determinized world seeds shared across all K candidates
            long seq = Interlocked.Increment(ref _searchSeq);
            int baseSeed = Environment.TickCount ^ unchecked((int)(seq * 1103515245));
            var worldSeeds = new int[worlds];
            for (int w = 0; w < worlds; w++)
                worldSeeds[w] = HashCode.Combine(baseSeed, mySeat, seq, w);

            int K = candidates.Count;
            var sumVal = new double[K];
            var okCnt = new int[K];
            var sem = new SemaphoreSlim(branchParallel);
            var jobs = new List<Task>(K * worlds);

            for (int ci = 0; ci < K; ci++)
            {
                int localCi = ci;
                var rootAction = CloneRoundInfo(actions[candidates[ci].ActIdx]);
                for (int w = 0; w < worlds; w++)
                {
                    int wSeed = worldSeeds[w];
                    jobs.Add(Task.Run(async () =>
                    {
                        await sem.WaitAsync();
                        try
                        {
                            var (ok, val) = await RunRolloutAsync(
                                snapshot, mySeat, rootAction, wSeed, minPlies, maxPlies,
                                requireRound3Leaf: isR2DryPass);
                            if (ok)
                            {
                                lock (sumVal)
                                {
                                    sumVal[localCi] += val;
                                    okCnt[localCi]++;
                                }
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

            int chosenIdx = cardGreedy;
            double bestScore = double.NegativeInfinity;
            for (int ci = 0; ci < K; ci++)
            {
                if (okCnt[ci] == 0) continue;
                var cand = candidates[ci];
                double q = sumVal[ci] / okCnt[ci];
                double score = q + priorWeight * Math.Log(Math.Max(minPriorFloor, cand.PriorProb));
                if (score > bestScore)
                {
                    bestScore = score;
                    chosenIdx = cand.ActIdx;
                }
            }
            return chosenIdx;
        }

        private async Task<(bool Ok, float Value)> RunRolloutAsync(
            GwentServerGame.SearchSnapshot snapshot,
            int mySeat,
            RoundInfo rootAction,
            int worldSeed,
            int minPlies,
            int maxPlies,
            bool requireRound3Leaf = false)
        {
            var state = new RolloutState
            {
                MySeat = mySeat,
                RootAction = rootAction,
                MinPlies = minPlies,
                MaxPlies = maxPlies,
                RequireRound3Leaf = requireRound3Leaf,
            };

            try
            {
                var fac0 = snapshot.GetFaction(0);
                var fac1 = snapshot.GetFaction(1);
                var p0 = new NeuralAIPlayer(_session, state, 0, fac0, fac1, snapshot.SmallRound, _turnInRound, _balancePoint);
                var p1 = new NeuralAIPlayer(_session, state, 1, fac1, fac0, snapshot.SmallRound, _turnInRound, _balancePoint);

                var fork = snapshot.ForkFair(p0, p1, mySeat, new Random(worldSeed), publicArchetypes: null);
                state.ForkGame = fork;

                var playTask = fork.Play();
                var done = await Task.WhenAny(playTask, Task.Delay(3500));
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
                if (!chosen.IsPass && chosen.HandCardIndex == -1) Data.IsMyLeader = false;
                await SendAsync(Operation.Create(UserOperationType.RoundOperate, chosen));
                return;
            }

            // Leaf check: align to mySeat so +V_pub(my_view) sees my full remaining hand & deck.
            // On R2 must-win catchup after enemy pass, require reaching Round 3 so 1-card plays,
            // 2-card catchups (e.g. Cantarella + follow-up), and 0-pt bricks are compared apples-to-apples at R3 start!
            bool depthReached = _rollout.PliesCompleted >= _rollout.MinPlies;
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
            int idx = actions.Count <= 1 ? 0 : InferArgmax(builder, 0, 0, 0, 1, false, 0, false, actions.Count, actInts, actFloats);
            var move = actions[idx];
            if (!move.IsPass && move.HandCardIndex == -1) Data.IsMyLeader = false;
            await SendAsync(Operation.Create(UserOperationType.RoundOperate, move));
        }

        private (List<RootCandidate> Candidates, double TopCardProb) BuildCardCandidates(
            float[] logits,
            float[] probs,
            List<RoundInfo> actions,
            int topK)
        {
            var groups = new Dictionary<string, (int BestIdx, float BestLogit, double SumProb)>(StringComparer.Ordinal);
            for (int i = 0; i < actions.Count; i++)
            {
                var act = actions[i];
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
                    groups[key] = logits[i] > g.BestLogit ? (i, logits[i], newSum) : (g.BestIdx, g.BestLogit, newSum);
                }
                else
                {
                    groups[key] = (i, logits[i], probs[i]);
                }
            }

            var sorted = groups.Values.OrderByDescending(g => g.SumProb).ToList();
            double topCardProb = sorted.Count > 0 ? sorted[0].SumProb : 1.0;

            int limit = Math.Min(Math.Max(1, topK), sorted.Count);
            var picked = new List<RootCandidate>(limit);
            bool pickedPass = false;
            for (int i = 0; i < sorted.Count && picked.Count < limit; i++)
            {
                var g = sorted[i];
                if (actions[g.BestIdx].IsPass) pickedPass = true;
                picked.Add(new RootCandidate(g.BestIdx, g.SumProb));
            }
            if (!pickedPass && groups.TryGetValue("PASS", out var pg))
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
