// Auto-synced V2/V3 feature encoder for Cynthia.Card.Server live NeuralAIPlayer.
// Exact byte-for-byte parity with tools/GwentSim/Core/ObservationEncoderV2.cs (FeatureVersion 2 & 3 + Zone 18 PublicHistory).
using System;
using System.Collections.Generic;
using System.Linq;
using Cynthia.Card;
using Cynthia.Card.Server;

namespace Cynthia.Card.Server.AI.V3
{
    internal sealed class CardVocab
    {
        public const short PadIdx = 0;
        public const short UnknownIdx = 1;

        private static readonly Lazy<CardVocab> _instance = new(() => new CardVocab());
        public static CardVocab Instance => _instance.Value;

        public IReadOnlyList<string> IdList { get; }
        private readonly Dictionary<string, short> _idToIndex;

        public int VocabSize => IdList.Count;

        private CardVocab()
        {
            var sorted = GwentMap.CardMap.Keys.OrderBy(k => k, StringComparer.Ordinal).ToList();
            var list = new List<string>(sorted.Count + 2) { "<PAD>", "<UNK>" };
            var map = new Dictionary<string, short>(sorted.Count + 2, StringComparer.Ordinal)
            {
                ["<PAD>"] = PadIdx,
                ["<UNK>"] = UnknownIdx,
            };
            foreach (var id in sorted)
            {
                short idx = (short)list.Count;
                list.Add(id);
                map[id] = idx;
            }
            IdList = list;
            _idToIndex = map;
        }

        public short GetIndex(string cardId)
        {
            if (string.IsNullOrEmpty(cardId)) return UnknownIdx;
            return _idToIndex.TryGetValue(cardId, out var idx) ? idx : UnknownIdx;
        }
    }

    internal static class ObservationEncoder
    {
        public static float WeatherSign(RowStatus status) => status switch
        {
            RowStatus.None => 0f,
            RowStatus.GoldenFroth or RowStatus.FullMoon => -1f,
            _ => 1f,
        };
    }

    internal sealed class DecisionContext
    {
        public ClientGameData Data;
        public int SmallRound;
        public int TurnInRound;
        public int MulliganRemaining;
        public bool IsBlueCoin;
        public int BalancePoint;
        public Faction MyFaction;
        public Faction EnemyFaction;
        public string EnemyLastPlayedCardId;
        public string EnemyPrevPlayedCardId;
        public string MenuTriggerCardId;
        public short LastMenuSwitchModeHash;
        public int LastMenuSwitchOptionIndex = -1;
        public float R1WinnerMe;
        public bool WentFirstThisRound;
        public int EnemyBanishedGolds;
        public int EnemyBanishedSilvers;
        public int EnemyBanishedCoppers;
        public int MyBanishedGolds;
        public int MyBanishedSilvers;
        public int MyBanishedCoppers;
        public int EncoderRev = 1; // 1 = v3.0 legacy compatible; 2 = v3.1 Tier 3 fixes
        public string MyLeaderCardId;
        public string EnemyLeaderCardId;
        public int MySeat;
        public bool IncludeHistory;
        public IReadOnlyList<PublicTurnEvent> PublicHistory;
        public Func<(IList<GameCard> EnemyHand, IList<GameCard> EnemyDeck)> PrivilegedProvider = null;
        public Func<GwentServerGame.SearchSnapshot> SnapshotProvider = null;
        public IReadOnlyList<RoundInfo> PlayOrPassActions = null;
    }

    /// <summary>Exact binary/tensor layout constants shared with ai/protocol.py.</summary>
    internal static class FeatureSpec
    {
        public const uint MsgHello = 0;
        public const uint MsgInferBatch = 1;
        public const uint MsgInferReply = 2;
        public const uint MsgGameEnd = 3;
        public const uint MsgAck = 4;
        public const uint MsgShutdown = 5;

        public const int GlobalIntDim = 4;
        public const int GlobalFloatDim = 64;

        public const int TokIntDim = 6;
        public const int TokFloatDim = 20;

        public const int ActIntDim = 5;
        public const int ActFloatDim = 12;

        public const int MaxPubTokens = 160;
        public const int MaxPrivTokens = 48;
        public const int MaxActions = 128;

        // Decision types (global_ints[0])
        public const short DecPlayOrPass = 0;
        public const short DecMulligan = 1;
        public const short DecSelectPlace = 2;
        public const short DecSelectMenu = 3;
        public const short DecSelectRow = 4;
        public const short DecPlayCard = 5;

        // Zone IDs (tok_ints[1])
        public const short ZonePad = 0;
        public const short ZoneMyHand = 1;
        public const short ZoneMyLeader = 2;
        public const short ZoneMyRow1 = 3;
        public const short ZoneMyRow2 = 4;
        public const short ZoneMyRow3 = 5;
        public const short ZoneEnemyRow1 = 6;
        public const short ZoneEnemyRow2 = 7;
        public const short ZoneEnemyRow3 = 8;
        public const short ZoneMyCemetery = 9;
        public const short ZoneEnemyCemetery = 10;
        public const short ZoneMyDeck = 11;
        public const short ZoneEnemyHandPub = 12;
        public const short ZoneEnemyLeader = 13;
        public const short ZoneMyStay = 14;
        public const short ZoneMenuOption = 15;
        public const short ZonePrivEnemyHand = 16;
        public const short ZonePrivEnemyDeck = 17;

        // Action kinds (act_ints[0])
        public const short ActPass = 0;
        public const short ActPlayToRow = 1;
        public const short ActPlaySpecial = 2;
        public const short ActMulliganSwap = 3;
        public const short ActMulliganStop = 4;
        public const short ActSelectPlace = 5;
        public const short ActSelectMenu = 6;
        public const short ActMenuStop = 7;
        public const short ActSelectRow = 8;
        public const short ActPlaceChained = 9;

        // Target row IDs (act_ints[2])
        public const short TargetNone = 0;
        public const short TargetMyRow1 = 1;
        public const short TargetMyRow2 = 2;
        public const short TargetMyRow3 = 3;
        public const short TargetEnemyRow1 = 4;
        public const short TargetEnemyRow2 = 5;
        public const short TargetEnemyRow3 = 6;
    }

    internal sealed class EncodedDecision
    {
        public short[] GlobalInts;       // [4]
        public float[] GlobalFloats;     // [64]
        public int PubLen;
        public short[] PubInts;          // [PubLen * 6]
        public float[] PubFloats;        // [PubLen * 20]
        public int PrivLen;
        public short[] PrivInts;         // [PrivLen * 6]
        public float[] PrivFloats;       // [PrivLen * 20]
        public int ActLen;
        public short[] ActInts;          // [ActLen * 5]
        public float[] ActFloats;        // [ActLen * 12]
    }

    /// <summary>
    /// Exact V2/V3 tensor layout constants shared with ai/v2 and ai/v3 Python training & ONNX export.
    /// Keeps V1 FeatureSpec untouched so V2/V3 can benchmark & distill directly against V1 (u1010) and V5 (u0600).
    /// V3 (Gwent-V6) preserves the exact V2 tensor dimensions while adding chronological canonical public play-history
    /// tokens in Zone 18 (ZoneHistoryPlay, up to 36 newest events -> MaxPubTokensV3 = 220).
    /// </summary>
    internal static class FeatureSpecV2
    {
        public const int ProtocolVersion = 2;
        public const int ProtocolVersionV3 = 3;

        public const uint ShardMagicV2 = 0x32564447; // "GDV2"
        public const uint ShardMagicV3 = 0x33564447; // "GDV3"

        public const uint MsgEvalBatch = 6;
        public const uint MsgEvalReply = 7;

        public const int GlobalIntDim = 8;
        public const int GlobalFloatDim = 96;

        public const int TokIntDim = 6;
        public const int TokFloatDim = 24;

        public const int ActIntDim = 6;
        public const int ActFloatDim = 16;

        public const short ZoneHistoryPlay = 18;

        public const int MaxPubTokens = 180;
        public const int MaxPubTokensV3 = 220;
        public const int MaxHistoryTokens = 36;
        public const int MaxPrivTokens = 48;
        public const int MaxActions = 128;

        public const sbyte EpisodeFull = 0;
        public const sbyte EpisodeHardFork = 1;
        public const sbyte EpisodeEndgameFork = 2;
    }

    /// <summary>
    /// V2 full public-state + privileged (hand + deck) feature encoder.
    /// - Strictly fair public features: adds leader persistence, last 2 enemy plays, public Gold/Silver/Bronze counting,
    ///   my deck tutor summaries, carryover, weather tick estimates, Igni/Scorch/Epidemic alignment, spy/reveal/ambush counts,
    ///   per-token global/row max/min indicators, and exact card_group_id for hierarchical factorized policy.
    /// - Privileged tokens (training only): opponent's current hand (zone 16) + unordered remaining deck (zone 17)
    ///   for both the 2-layer Cross-Attention Privileged Critic and exact ground-truth Card-Level Belief supervision.
    /// </summary>
    internal static class ObservationEncoderV2
    {
        private static readonly HashSet<string> Tier1EngineCardIds = new(StringComparer.Ordinal)
        {
            "34005", "34003", "64009", "64035", "64036", "64037", "64017", "64022",
            "24022", "24010", "24031", "34016", "44011", "44013", "44008", "54006",
            "54010", "54007", "24013", "24003", "22009", "22011", "13010", "12008",
            "12010", "12014", "62005", "64008", "44022", "44012", "54009", "54012",
            "64018", "24015", "70169", "70184",
        };

        private static readonly HashSet<string> Tier2EngineCardIds = new(StringComparer.Ordinal)
        {
            "24009", "34011", "34014", "44007", "43004", "53007", "53008", "54011",
            "63004", "63005", "13015", "70084", "24007", "24017", "24037", "64019",
            "12019",
        };

        private static float GetPublicEnginePriority(CardStatus card, bool visible)
        {
            if (!visible || card == null || card.IsLock || string.IsNullOrEmpty(card.CardId)) return 0f;
            if (Tier1EngineCardIds.Contains(card.CardId)) return 1.0f;
            if (Tier2EngineCardIds.Contains(card.CardId)) return 0.5f;
            return 0f;
        }

        private static int CountMyAlchemyCards(ClientGameData data)
        {
            int cnt = 0;
            void Scan(IList<CardStatus> list)
            {
                if (list == null) return;
                for (int i = 0; i < list.Count; i++)
                {
                    var c = list[i];
                    if (c != null && !string.IsNullOrEmpty(c.CardId) &&
                        GwentMap.CardMap.TryGetValue(c.CardId, out var info) &&
                        info.Categories != null && info.Categories.Contains(Categorie.Alchemy))
                        cnt++;
                }
            }
            Scan(data.MyHandCard);
            Scan(data.MyDeck);
            Scan(data.MyCemetery);
            return cnt;
        }

        private static float EstimatePublicTargetDamage(
            string trigCardId, CardStatus triggerCard, CardStatus targetCard, bool targetVisible, ClientGameData data, int menuSwitchOpt = -1,
            int targetRowCnt = 0, int encoderRev = 1)
        {
            if (string.IsNullOrEmpty(trigCardId)) return 0f;
            switch (trigCardId)
            {
                case "34005": return 2f;   // Impera Enforcers
                case "14003": return 9f;   // Alzur's Thunder
                case "44014": return 2f;   // Reinforced Ballista
                case "44018": return 3f;   // Battering Ram
                case "44017": return 1f;   // Ballista
                case "44015": return 1f;   // Trebuchet
                case "34015": return (targetVisible && targetCard != null && targetCard.IsSpying) ? 6f : 3f; // Deithwen Arbalest
                case "34022":
                case "34034":
                case "34035":
                case "34036": return Math.Clamp(CountMyAlchemyCards(data), 1, 15); // Viper Witcher
                case "34029": return 10f;  // Assassin
                case "32015": return encoderRev >= 2 ? 8f : 10f;  // Assassination (penetrating 8 dmg in v3.1)
                case "34020": return 7f;   // Nauzicaa Brigade
                case "34019": return 5f;   // Fire Scorpion
                case "33010": return encoderRev >= 2 ? 0f : 1f;   // Auckes (pure lock in v3.1)
                case "33011": return 3f;   // Peter Saar Gwynleve
                case "13040": return menuSwitchOpt == 0 ? 0f : 6f;   // Mandrake: 0=Strengthen+6, 1=Weaken-6
                case "14013": return menuSwitchOpt == 0 ? 0f : 3f;   // Mardroeme: 0=Strengthen+3, 1=Weaken-3
                case "12036": return 8f;   // Vigo's Muzzle
                case "13014":
                case "12016": return 15f;  // Eskel / Pathfinder
                case "42003": return triggerCard != null ? Math.Max(1f, triggerCard.Strength + triggerCard.HealthStatus + Math.Max(0, triggerCard.Armor)) : 8f; // Seltkirk
                case "52007": return 8f;   // Iorveth
                case "54008": return 3f;   // Dol Blathanna Archer
                case "64021": return 5f;   // Tuirseach Hunter
                case "64014": return encoderRev >= 2 ? Math.Max(1f, targetRowCnt + 1f) : 1f;   // An Craite Whaler
                case "62011":
                case "13025": return 15f;  // Coral / Artefact Compression
                case "23022": return 12f;  // Parasite
                case "24014": return 2f;   // Drowner
                case "23009": return 2f;   // Jotunn
                case "32008": return (targetVisible && targetCard != null && targetCard.IsSpying) ? 20f : 4f; // Menno Coehoorn
                case "41001": return 4f;   // King Radovid V
                case "70041": return 6f;   // Giga Scorpion Decoction
                case "21005": return (targetVisible && targetCard != null) ? Math.Max(1f, (float)Math.Ceiling((targetCard.Strength + targetCard.HealthStatus) * 0.5f)) : 6f; // Unseen Elder (drain half)
                case "14004": return 4f;   // Arachas Venom (4 dmg x3 adjacent)
                case "70025": return (triggerCard != null && triggerCard.HealthStatus < 0) ? (float)(-triggerCard.HealthStatus) : 4f; // Syanna
                case "70157": return (targetVisible && targetCard != null && (((targetCard.Strength + targetCard.HealthStatus) & 1) != 0)) ? 6f : 0f; // Wisteria: odd=6dmg, even=6boost
                default: return 0f;
            }
        }

        private static float ComputeTargetLethality(
            string trigCardId, CardStatus targetCard, bool visible, bool isEnemy, float curPow, float expectedDmg, float engineScore, int menuSwitchOpt = -1,
            int encoderRev = 1)
        {
            if (!visible || targetCard == null) return 0f;
            // Wisteria (70157): even-strength ally gets +6 boost -> explicit positive signal
            if (trigCardId == "70157" && !isEnemy)
            {
                return (((int)Math.Round(curPow) & 1) == 0) ? 0.85f : 0f;
            }
            // Mandrake (13040: Heal+Strengthen+6) / Mardroeme (14013: Reset+Strengthen+3) mode 0 -> scaled positive signal on allies
            if ((trigCardId is "13040" or "14013") && menuSwitchOpt == 0 && !isEnemy)
            {
                if (targetCard.HealthStatus < 0)
                    return Math.Clamp(0.45f + (-targetCard.HealthStatus) * 0.05f, 0.50f, 1.0f);
                if (targetCard.IsSpying)
                    return 0.2f;
                if (trigCardId == "14013")
                {
                    if (targetCard.HealthStatus == 0) return engineScore >= 1.0f ? 0.45f : 0.30f;
                    if (targetCard.HealthStatus == 1) return 0.20f;
                    if (targetCard.HealthStatus == 2) return 0.10f;
                    return 0f;
                }
                return engineScore >= 1.0f ? 0.55f : 0.35f;
            }
            if (!isEnemy) return 0f;
            float leth = 0f;
            if (expectedDmg > 0f)
            {
                if (trigCardId == "12036") // Muzzle steals <= 8 power
                {
                    leth = curPow <= 8f ? 1.0f : 0f;
                }
                else if (trigCardId == "32008" && targetCard.IsSpying)
                {
                    leth = 1.0f;
                }
                else if (trigCardId == "21005") // Unseen Elder: draining high-power enemy is high value
                {
                    leth = curPow >= 10f ? 0.9f : (curPow >= 6f ? 0.5f : 0.2f);
                }
                else if (trigCardId is "13040" or "14013") // Reset+Weaken bypasses Shield & Armor; banishes at base Strength <= expectedDmg
                {
                    if (targetCard.Strength > 0 && targetCard.Strength <= expectedDmg) leth = 1.0f;
                    else if (targetCard.HealthStatus >= 6) leth = 0.9f;
                    else if (targetCard.Strength > 0 && targetCard.Strength <= expectedDmg * 2f) leth = 0.5f;
                }
                else if (!targetCard.IsShield)
                {
                    float effHp = (encoderRev >= 2 && trigCardId == "32015")
                        ? curPow
                        : curPow + (targetCard.Armor > 0 ? targetCard.Armor : 0);
                    if (effHp > 0f && effHp <= expectedDmg) leth = 1.0f;
                    else if (effHp > 0f && effHp <= expectedDmg * 2f) leth = 0.5f;
                }
            }
            // High-value lock / reset / transform indicator
            bool isModalReset = trigCardId is "13040" or "14013";
            if ((trigCardId is "13025" or "62011" or "43011" or "33010" or "33011" or "41001") ||
                (isModalReset && menuSwitchOpt != 0))
            {
                if (engineScore >= 1.0f || targetCard.HealthStatus >= 4)
                    leth = Math.Max(leth, 0.8f);
            }
            return leth;
        }

        private static readonly RowPosition[] MyRows = { RowPosition.MyRow1, RowPosition.MyRow2, RowPosition.MyRow3 };
        private static readonly RowPosition[] EnemyRows = { RowPosition.EnemyRow1, RowPosition.EnemyRow2, RowPosition.EnemyRow3 };

        private static TokenBuilderV2 CreateBuilder(DecisionContext ctx) =>
            new TokenBuilderV2(ctx.IncludeHistory ? FeatureSpecV2.MaxPubTokensV3 : FeatureSpecV2.MaxPubTokens);

        public static (EncodedDecision Enc, List<RoundInfo> Actions) EncodePlayOrPass(DecisionContext ctx)
        {
            var data = ctx.Data;
            var builder = CreateBuilder(ctx);
            AddStandardZones(builder, data, selectableLocs: null, alreadySelectedLocs: null, triggerLoc: null, ctx: ctx);

            var actions = new List<RoundInfo>(56);
            var actInts = new List<short>(56 * FeatureSpecV2.ActIntDim);
            var actFloats = new List<float>(56 * FeatureSpecV2.ActFloatDim);
            var groupCounts = new Dictionary<int, int>(24);
            var actionGroups = new List<int>(56);

            // Group 0: Pass (always legal in GetDragOrPass)
            actions.Add(new RoundInfo { IsPass = true });
            actionGroups.Add(0);
            groupCounts[0] = 1;
            AddActionRaw(actInts, actFloats, FeatureSpec.ActPass, -1, FeatureSpec.TargetNone, -1, -1, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1f, 1f, 0f);

            var playableIndices = new List<(int HandIndex, CardStatus Card, RowPosition SrcRow, int SrcIdx)>();
            // Encode Leader BEFORE hand cards so MaxActions=128 never truncates the Leader on 13+ card hands (M12)
            if (data.IsMyLeader && data.MyLeader != null && data.MyLeader.Count > 0 && data.MyLeader[0] != null)
            {
                playableIndices.Add((-1, data.MyLeader[0], RowPosition.MyLeader, 0));
            }
            for (int i = 0; i < data.MyHandCard.Count; i++)
            {
                var c = data.MyHandCard[i];
                if (c != null && !string.IsNullOrEmpty(c.CardId))
                    playableIndices.Add((i, c, RowPosition.MyHand, i));
            }

            // Deduplicate identical hand-card copies for the action list ONLY (AddStandardZones keeps all tokens for card counting)
            var uniquePlayables = new List<(int HandIndex, CardStatus Card, RowPosition SrcRow, int SrcIdx, string GKey)>(playableIndices.Count);
            var seenActionKeys = new HashSet<string>(playableIndices.Count, StringComparer.Ordinal);
            foreach (var item in playableIndices)
            {
                var card = item.Card;
                if (!GwentMap.CardMap.ContainsKey(card.CardId)) continue;
                string gKey = item.HandIndex == -1
                    ? "LEADER"
                    : $"{card.CardId}|{card.Strength}|{card.HealthStatus}|{card.Armor}|{(card.IsShield ? 1 : 0)}|{(card.IsReveal ? 1 : 0)}|{(card.IsDoomed ? 1 : 0)}|{(card.IsResilience ? 1 : 0)}";
                if (seenActionKeys.Add(gKey))
                    uniquePlayables.Add((item.HandIndex, card, item.SrcRow, item.SrcIdx, gKey));
            }

            int adaptiveMaxSlots = ComputeAdaptiveMaxSlotsPerRow(data, passCount: 1, uniquePlayables);

            // Assign a unique card_group_id per unique playable card entry
            var keyToGroup = new Dictionary<string, short>(24, StringComparer.Ordinal);
            short nextGroup = 1;

            foreach (var (handIdx, card, srcRow, srcIdx, gKey) in uniquePlayables)
            {
                if (!GwentMap.CardMap.TryGetValue(card.CardId, out var info)) continue;
                int primaryTok = builder.GetTokenIndex(srcRow, srcIdx);
                var useInfo = info.CardUseInfo;

                if (!keyToGroup.TryGetValue(gKey, out short grpId))
                {
                    grpId = nextGroup++;
                    keyToGroup[gKey] = grpId;
                }

                float rarityScore = card.Group == Group.Gold ? 1.0f : (card.Group == Group.Silver ? 0.5f : (card.Group == Group.Leader ? 0.8f : 0.0f));

                if (useInfo == CardUseInfo.AnyPlace || useInfo == CardUseInfo.MyPlace || useInfo == CardUseInfo.EnemyPlace)
                {
                    if (actions.Count >= FeatureSpecV2.MaxActions) break;
                    actions.Add(new RoundInfo
                    {
                        IsPass = false,
                        HandCardIndex = handIdx,
                        CardLocation = new CardLocation { RowPosition = RowPosition.SpecialPlace, CardIndex = 0 },
                    });
                    actionGroups.Add(grpId);
                    groupCounts[grpId] = groupCounts.GetValueOrDefault(grpId, 0) + 1;
                    AddActionRaw(actInts, actFloats, FeatureSpec.ActPlaySpecial, primaryTok, FeatureSpec.TargetNone, -1, -1, grpId,
                        0, 0, 0, 0, 0, 0, 0, 0, useInfo == CardUseInfo.EnemyPlace ? 1f : 0f,
                        (card.Strength + card.HealthStatus) / 30f, 0, 0,
                        0f, 0f, 0f, rarityScore);
                }
                else
                {
                    var placements = EnumerateSmartPlacements(data, useInfo, adaptiveMaxSlots);
                    if (placements.Count == 0)
                    {
                        if (actions.Count < FeatureSpecV2.MaxActions)
                        {
                            actions.Add(new RoundInfo
                            {
                                IsPass = false,
                                HandCardIndex = handIdx,
                                CardLocation = new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 },
                            });
                            actionGroups.Add(grpId);
                            groupCounts[grpId] = groupCounts.GetValueOrDefault(grpId, 0) + 1;
                            AddActionRaw(actInts, actFloats, FeatureSpec.ActPlayToRow, primaryTok, FeatureSpec.TargetNone, -1, -1, grpId,
                                0, 1f, 0, 0, 0, 0, 0, 0, 0, (card.Strength + card.HealthStatus) / 30f, 0, 0,
                                0f, 0f, 0f, rarityScore);
                        }
                    }
                    else
                    {
                        foreach (var loc in placements)
                        {
                            if (actions.Count >= FeatureSpecV2.MaxActions) break;
                            actions.Add(new RoundInfo
                            {
                                IsPass = false,
                                HandCardIndex = handIdx,
                                CardLocation = loc,
                            });
                            actionGroups.Add(grpId);
                            groupCounts[grpId] = groupCounts.GetValueOrDefault(grpId, 0) + 1;
                            AddPlacementAction(builder, data, actInts, actFloats,
                                FeatureSpec.ActPlayToRow, primaryTok, loc, grpId, card.Strength + card.HealthStatus, rarityScore);
                        }
                    }
                }
            }

            // Fill in per-group cardinality features [13] isSingleSlotGroup and [14] 1/groupSize
            for (int a = 0; a < actions.Count; a++)
            {
                int cnt = Math.Max(1, groupCounts[actionGroups[a]]);
                int fBase = a * FeatureSpecV2.ActFloatDim;
                actFloats[fBase + 13] = cnt == 1 ? 1f : 0f;
                actFloats[fBase + 14] = 1f / cnt;
            }

            var enc = FinalizeDecision(ctx, builder, FeatureSpec.DecPlayOrPass, 0, 0, 1, false, 0, false,
                actions.Count, actInts, actFloats);
            return (enc, actions);
        }

        public static (EncodedDecision Enc, List<int> Actions) EncodeMulligan(DecisionContext ctx)
        {
            var data = ctx.Data;
            var builder = CreateBuilder(ctx);
            AddStandardZones(builder, data, selectableLocs: null, alreadySelectedLocs: null, triggerLoc: null, ctx: ctx);

            var actions = new List<int>(12);
            var actInts = new List<short>(12 * FeatureSpecV2.ActIntDim);
            var actFloats = new List<float>(12 * FeatureSpecV2.ActFloatDim);

            actions.Add(-1);
            AddActionRaw(actInts, actFloats, FeatureSpec.ActMulliganStop, -1, FeatureSpec.TargetNone, -1, -1, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0f, 1f, 1f, 0f);

            for (int i = 0; i < data.MyHandCard.Count && actions.Count < FeatureSpecV2.MaxActions; i++)
            {
                var c = data.MyHandCard[i];
                if (c == null) continue;
                int tokIdx = builder.GetTokenIndex(RowPosition.MyHand, i);
                short grpId = (short)actions.Count;
                float rarityScore = c.Group == Group.Gold ? 1.0f : (c.Group == Group.Silver ? 0.5f : 0.0f);
                actions.Add(i);
                AddActionRaw(actInts, actFloats, FeatureSpec.ActMulliganSwap, tokIdx, FeatureSpec.TargetNone, -1, -1, grpId,
                    0, 0, 0, 0, (i + 0.5f) / Math.Max(1, data.MyHandCard.Count), 0, 0, 0, 0,
                    (c.Strength + c.HealthStatus) / 30f, 0, 0,
                    0f, 1f, 1f, rarityScore);
            }

            var enc = FinalizeDecision(ctx, builder, FeatureSpec.DecMulligan, 0, 9,
                ctx.MulliganRemaining, true, 0, false, actions.Count, actInts, actFloats);
            return (enc, actions);
        }

        public static (EncodedDecision Enc, List<CardLocation> Actions) EncodeSelectPlace(
            DecisionContext ctx,
            PlaceSelectCardsInfo info,
            IReadOnlyList<CardLocation> remainingLegal,
            HashSet<(RowPosition, int)> alreadySelected)
        {
            var data = ctx.Data;
            var selectableSet = new HashSet<(RowPosition, int)>();
            foreach (var loc in remainingLegal) selectableSet.Add((loc.RowPosition, loc.CardIndex));

            var builder = CreateBuilder(ctx);
            AddStandardZones(builder, data, selectableSet, alreadySelected, info.SelectCard, ctx: ctx, triggerModeHash: ctx.LastMenuSwitchModeHash);

            var triggerCard = SafeGetCard(data, info.SelectCard);
            string trigCardId = (triggerCard != null && !string.IsNullOrEmpty(triggerCard.CardId))
                ? triggerCard.CardId
                : ctx.MenuTriggerCardId;
            short triggerCardIdx = ResolveCardIdxAt(data, info.SelectCard);
            if (triggerCardIdx <= 1 && !string.IsNullOrEmpty(trigCardId))
                triggerCardIdx = CardVocab.Instance.GetIndex(trigCardId);

            var actions = new List<CardLocation>(remainingLegal.Count);
            var actInts = new List<short>(remainingLegal.Count * FeatureSpecV2.ActIntDim);
            var actFloats = new List<float>(remainingLegal.Count * FeatureSpecV2.ActFloatDim);

            foreach (var loc in remainingLegal)
            {
                if (actions.Count >= FeatureSpecV2.MaxActions) break;
                int tokIdx = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex);
                short tRow = ToTargetRowId(loc.RowPosition);
                GetRowStats(data, loc.RowPosition, out float rowPts, out int rowCnt, out float rowHaz, out float rowWea, out float rowMax);

                int leftTok = -1, rightTok = -1;
                float leftCrew = 0, rightCrew = 0;
                if (loc.RowPosition.IsOnPlace())
                {
                    var rowList = data.GetRow(loc.RowPosition);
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

                var targetCard = SafeGetCard(data, loc);
                bool visible = targetCard != null && !targetCard.Conceal && !targetCard.IsCardBack;
                bool isEnemy = IsEnemyZone(loc.RowPosition);
                float curPow = visible ? (targetCard.Strength + targetCard.HealthStatus) : 0f;
                float rarityScore = visible ? (targetCard.Group == Group.Gold ? 1.0f : (targetCard.Group == Group.Silver ? 0.5f : 0.0f)) : 0f;
                float engineScore = GetPublicEnginePriority(targetCard, visible);
                float expectedDmg = EstimatePublicTargetDamage(trigCardId, triggerCard, targetCard, visible, data, ctx.LastMenuSwitchOptionIndex, rowCnt, ctx.EncoderRev);
                float lethalityScore = ComputeTargetLethality(trigCardId, targetCard, visible, isEnemy, curPow, expectedDmg, engineScore, ctx.LastMenuSwitchOptionIndex, ctx.EncoderRev);
                short grpId = (short)actions.Count;

                actions.Add(loc);
                AddActionRaw(actInts, actFloats, FeatureSpec.ActSelectPlace, tokIdx, tRow, leftTok, rightTok, grpId,
                    rowPts / 50f, rowCnt / 9f, rowHaz, rowWea,
                    rowCnt > 0 ? (loc.CardIndex + 0.5f) / rowCnt : 0f,
                    (leftTok >= 0 && rightTok >= 0) ? 1f : 0f,
                    leftCrew / 3f, rightCrew / 3f,
                    isEnemy ? 1f : 0f,
                    curPow / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f,
                    Math.Clamp(expectedDmg / 15f, 0f, 1.5f), lethalityScore, engineScore, rarityScore);
            }

            int remainingCount = Math.Max(1, info.SelectCount - alreadySelected.Count);
            short placeMenuTitleId = (short)(ctx.LastMenuSwitchOptionIndex >= 0 ? 32 + Math.Clamp(ctx.LastMenuSwitchOptionIndex, 0, 15) : 0);
            var enc = FinalizeDecision(ctx, builder, FeatureSpec.DecSelectPlace, triggerCardIdx, placeMenuTitleId,
                remainingCount, false, info.Range, false, actions.Count, actInts, actFloats);
            return (enc, actions);
        }

        public static (EncodedDecision Enc, List<int> Actions) EncodeSelectMenu(
            DecisionContext ctx,
            MenuSelectCardInfo info,
            HashSet<int> alreadySelected)
        {
            var data = ctx.Data;
            var builder = CreateBuilder(ctx);

            bool isCoinBid = info.Title != null && info.Title.Contains("后手价值");
            short titleId = ClassifyMenuTitle(info.Title, ctx.EncoderRev);
            short triggerCardIdx = 0;
            if (!isCoinBid)
            {
                string trigId = null;
                if (data.MyStay != null && data.MyStay.Count > 0 && data.MyStay[0] != null && !string.IsNullOrEmpty(data.MyStay[0].CardId))
                    trigId = data.MyStay[0].CardId;
                else if (!string.IsNullOrEmpty(ctx.MenuTriggerCardId))
                    trigId = ctx.MenuTriggerCardId;
                else if (!string.IsNullOrEmpty(ctx.EnemyLastPlayedCardId))
                    trigId = ctx.EnemyLastPlayedCardId;
                if (!string.IsNullOrEmpty(trigId))
                    triggerCardIdx = CardVocab.Instance.GetIndex(trigId);
            }

            var optionTokenMap = new int[info.SelectList.Count];
            Array.Fill(optionTokenMap, -1);
            for (int i = 0; i < info.SelectList.Count; i++)
            {
                var card = info.SelectList[i];
                bool picked = alreadySelected.Contains(i);
                bool isEnemyOpt = !isCoinBid && IsEnemyMenuOption(card);
                short modeHash = ComputeMenuModeHash(card, isCoinBid);
                if (modeHash == 0 && isEnemyOpt)
                    modeHash = 255; // Distinct enemy-ownership tag for mixed-zone menus (Assire/Henry/Ozzrel/Necromancy)
                int tokIdx = builder.AddCardToken(card, FeatureSpec.ZoneMenuOption,
                    posNorm: (i + 0.5f) / Math.Max(1, info.SelectList.Count),
                    isSelectable: !picked,
                    isAlreadySelected: picked,
                    isTriggerSource: false,
                    maskHidden: card == null || card.IsCardBack,
                    modeHashOverride: modeHash);
                optionTokenMap[i] = tokIdx;
            }

            AddStandardZones(builder, data, selectableLocs: null, alreadySelectedLocs: null, triggerLoc: null, ctx: ctx);

            var actions = new List<int>(info.SelectList.Count + 1);
            var actInts = new List<short>((info.SelectList.Count + 1) * FeatureSpecV2.ActIntDim);
            var actFloats = new List<float>((info.SelectList.Count + 1) * FeatureSpecV2.ActFloatDim);

            if (info.IsCanOver)
            {
                actions.Add(-1);
                AddActionRaw(actInts, actFloats, FeatureSpec.ActMenuStop, -1, FeatureSpec.TargetNone, -1, -1, 0,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0f, 1f, 1f, 0f);
            }

            for (int i = 0; i < info.SelectList.Count && actions.Count < FeatureSpecV2.MaxActions; i++)
            {
                if (alreadySelected.Contains(i)) continue;
                var card = info.SelectList[i];
                bool visible = card != null && !card.IsCardBack;
                bool isEnemyOpt = !isCoinBid && IsEnemyMenuOption(card);
                float numVal = visible ? (card.Strength + card.HealthStatus) : 0f;
                float rarityScore = visible ? (card.Group == Group.Gold ? 1.0f : (card.Group == Group.Silver ? 0.5f : 0.0f)) : 0f;
                short grpId = (short)actions.Count;

                actions.Add(i);
                AddActionRaw(actInts, actFloats, FeatureSpec.ActSelectMenu, optionTokenMap[i], FeatureSpec.TargetNone, -1, -1, grpId,
                    0, 0, 0, 0, (i + 0.5f) / Math.Max(1, info.SelectList.Count),
                    0, 0, 0, isEnemyOpt ? 1f : 0f, numVal / 30f, 0, 0,
                    0f, 1f, 1f, rarityScore);
            }

            int remainingCount = Math.Max(1, info.SelectCount - alreadySelected.Count);
            var enc = FinalizeDecision(ctx, builder, FeatureSpec.DecSelectMenu, triggerCardIdx, titleId,
                remainingCount, info.IsCanOver, 0, isCoinBid, actions.Count, actInts, actFloats);
            return (enc, actions);
        }

        public static (EncodedDecision Enc, List<RowPosition> Actions) EncodeSelectRow(
            DecisionContext ctx,
            CardLocation selectCard,
            IList<RowPosition> rowPart)
        {
            var data = ctx.Data;
            var builder = CreateBuilder(ctx);
            AddStandardZones(builder, data, selectableLocs: null, alreadySelectedLocs: null, triggerLoc: selectCard, ctx: ctx, triggerModeHash: ctx.LastMenuSwitchModeHash);

            short triggerCardIdx = ResolveCardIdxAt(data, selectCard);
            var actions = new List<RowPosition>(rowPart.Count);
            var actInts = new List<short>(rowPart.Count * FeatureSpecV2.ActIntDim);
            var actFloats = new List<float>(rowPart.Count * FeatureSpecV2.ActFloatDim);

            foreach (var rowPos in rowPart)
            {
                if (actions.Count >= FeatureSpecV2.MaxActions) break;
                short tRow = ToTargetRowId(rowPos);
                GetRowStats(data, rowPos, out float rowPts, out int rowCnt, out float rowHaz, out float rowWea, out float rowMax);
                // C1 fix: share grpId=0 across all candidate rows so slot_head (rowPts/weather/hazard/Igni) drives selection
                const short grpId = 0;

                actions.Add(rowPos);
                AddActionRaw(actInts, actFloats, FeatureSpec.ActSelectRow, -1, tRow, -1, -1, grpId,
                    rowPts / 50f, rowCnt / 9f, rowHaz, rowWea,
                    0, 0, 0, 0, IsEnemyZone(rowPos) ? 1f : 0f,
                    rowPts / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f,
                    0f, 1f, 1f, 0f);
            }

            short rowMenuTitleId = (short)(ctx.LastMenuSwitchOptionIndex >= 0 ? 32 + Math.Clamp(ctx.LastMenuSwitchOptionIndex, 0, 15) : 0);
            var enc = FinalizeDecision(ctx, builder, FeatureSpec.DecSelectRow, triggerCardIdx, rowMenuTitleId,
                1, false, 0, false, actions.Count, actInts, actFloats);
            return (enc, actions);
        }

        public static (EncodedDecision Enc, List<CardLocation> Actions) EncodePlayCard(
            DecisionContext ctx,
            CardLocation stayLocation)
        {
            var data = ctx.Data;
            var builder = CreateBuilder(ctx);
            AddStandardZones(builder, data, selectableLocs: null, alreadySelectedLocs: null, triggerLoc: stayLocation, ctx: ctx);

            var card = SafeGetCard(data, stayLocation);
            short triggerCardIdx = card != null ? CardVocab.Instance.GetIndex(card.CardId) : CardVocab.UnknownIdx;
            int primaryTok = builder.GetTokenIndex(stayLocation.RowPosition, stayLocation.CardIndex);

            CardUseInfo useInfo = CardUseInfo.MyRow;
            if (card != null && !string.IsNullOrEmpty(card.CardId) && GwentMap.CardMap.TryGetValue(card.CardId, out var info))
                useInfo = info.CardUseInfo;

            var placements = EnumerateSmartPlacements(data, useInfo, maxSlotsPerRow: 10);
            var actions = new List<CardLocation>(Math.Max(1, placements.Count));
            var actInts = new List<short>(Math.Max(1, placements.Count) * FeatureSpecV2.ActIntDim);
            var actFloats = new List<float>(Math.Max(1, placements.Count) * FeatureSpecV2.ActFloatDim);
            float rarityScore = card != null ? (card.Group == Group.Gold ? 1.0f : (card.Group == Group.Silver ? 0.5f : 0.0f)) : 0f;

            if (placements.Count == 0)
            {
                actions.Add(new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 });
                AddActionRaw(actInts, actFloats, FeatureSpec.ActPlaceChained, primaryTok, FeatureSpec.TargetNone, -1, -1, 0,
                    0, 1f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0f, 1f, 1f, rarityScore);
            }
            else
            {
                float cardPow = card != null ? (card.Strength + card.HealthStatus) : 0f;
                foreach (var loc in placements)
                {
                    if (actions.Count >= FeatureSpecV2.MaxActions) break;
                    // C1 fix: share grpId=0 across all chained placements of the same stay card so slot_head drives row/neighbor choice
                    const short grpId = 0;
                    actions.Add(loc);
                    AddPlacementAction(builder, data, actInts, actFloats,
                        FeatureSpec.ActPlaceChained, primaryTok, loc, grpId, cardPow, rarityScore);
                }
            }

            var enc = FinalizeDecision(ctx, builder, FeatureSpec.DecPlayCard, triggerCardIdx, 0,
                1, false, 0, false, actions.Count, actInts, actFloats);
            return (enc, actions);
        }

        private static int CountRowSlots(IList<CardStatus> row, int maxSlotsPerRow)
        {
            int cnt = row.Count;
            if (cnt >= GwentGlobalSetting.RowMaxCount) return 0;
            return Math.Min(cnt + 1, maxSlotsPerRow);
        }

        private static int ComputeAdaptiveMaxSlotsPerRow(
            ClientGameData data,
            int passCount,
            IReadOnlyList<(int HandIndex, CardStatus Card, RowPosition SrcRow, int SrcIdx, string GKey)> uniquePlayables)
        {
            int specialCount = 0;
            int myRowUnits = 0, enemyRowUnits = 0, anyRowUnits = 0;
            for (int i = 0; i < uniquePlayables.Count; i++)
            {
                var c = uniquePlayables[i].Card;
                if (!GwentMap.CardMap.TryGetValue(c.CardId, out var info)) continue;
                var u = info.CardUseInfo;
                if (u == CardUseInfo.AnyPlace || u == CardUseInfo.MyPlace || u == CardUseInfo.EnemyPlace)
                    specialCount++;
                else if (u == CardUseInfo.MyRow)
                    myRowUnits++;
                else if (u == CardUseInfo.EnemyRow)
                    enemyRowUnits++;
                else if (u == CardUseInfo.AnyRow)
                    anyRowUnits++;
            }

            for (int m = 10; m >= 1; m--)
            {
                int mySlots = CountRowSlots(data.MyPlace[0], m) + CountRowSlots(data.MyPlace[1], m) + CountRowSlots(data.MyPlace[2], m);
                int enSlots = CountRowSlots(data.EnemyPlace[0], m) + CountRowSlots(data.EnemyPlace[1], m) + CountRowSlots(data.EnemyPlace[2], m);
                int myPerUnit = mySlots > 0 ? mySlots : 1;
                int enPerUnit = enSlots > 0 ? enSlots : 1;
                int anyPerUnit = (mySlots + enSlots) > 0 ? (mySlots + enSlots) : 1;
                int total = passCount + specialCount + myRowUnits * myPerUnit + enemyRowUnits * enPerUnit + anyRowUnits * anyPerUnit;
                if (total <= FeatureSpecV2.MaxActions)
                    return m;
            }
            return 1;
        }

        private static int GetPlacementAnchorPriority(CardStatus c)
        {
            if (c == null || c.Conceal || c.IsCardBack) return 0;
            int score = 0;
            if (!c.IsLock && !string.IsNullOrEmpty(c.CardId))
            {
                if (Tier1EngineCardIds.Contains(c.CardId)) score += 4;
                else if (Tier2EngineCardIds.Contains(c.CardId)) score += 2;
            }
            if (c.IsCountdown) score += 2;
            if (c.HealthStatus < 0) score += 2;
            if (c.CrewCount > 0) score += 2;
            return score;
        }

        private static List<CardLocation> EnumerateSmartPlacements(ClientGameData data, CardUseInfo range, int maxSlotsPerRow = 10)
        {
            var res = new List<CardLocation>(24);
            if (range == CardUseInfo.AnyPlace || range == CardUseInfo.MyPlace || range == CardUseInfo.EnemyPlace)
            {
                res.Add(new CardLocation { RowPosition = RowPosition.SpecialPlace, CardIndex = 0 });
                return res;
            }

            void AddRowSlots(RowPosition rp, IList<CardStatus> row)
            {
                int cnt = row.Count;
                if (cnt >= GwentGlobalSetting.RowMaxCount) return;
                if (cnt == 0)
                {
                    res.Add(new CardLocation { RowPosition = rp, CardIndex = 0 });
                    return;
                }
                int cap = Math.Max(1, maxSlotsPerRow);
                if (cnt + 1 <= cap)
                {
                    for (int idx = 0; idx <= cnt; idx++)
                        res.Add(new CardLocation { RowPosition = rp, CardIndex = idx });
                    return;
                }

                // Extreme swarm overflow fallback: keep both edges, slots adjacent to priority units, midpoint, and evenly spaced slots
                var chosen = new HashSet<int>();
                chosen.Add(0);
                if (chosen.Count < cap) chosen.Add(cnt);

                if (chosen.Count < cap && cnt >= 2)
                {
                    var scored = new List<(int Idx, int Score)>(cnt - 1);
                    int mid = cnt / 2;
                    for (int idx = 1; idx < cnt; idx++)
                    {
                        int score = GetPlacementAnchorPriority(row[idx - 1]) + GetPlacementAnchorPriority(row[idx]);
                        scored.Add((idx, score));
                    }
                    scored.Sort((a, b) =>
                    {
                        int cmp = b.Score.CompareTo(a.Score);
                        if (cmp != 0) return cmp;
                        return Math.Abs(a.Idx - mid).CompareTo(Math.Abs(b.Idx - mid));
                    });
                    // Take strictly prioritized neighbor slots first
                    for (int i = 0; i < scored.Count && chosen.Count < cap; i++)
                    {
                        if (scored[i].Score > 0)
                            chosen.Add(scored[i].Idx);
                    }
                    // Include midpoint
                    if (chosen.Count < cap) chosen.Add(mid);
                    // Fill remaining evenly across 1..cnt-1
                    int remaining = cap - chosen.Count;
                    if (remaining > 0)
                    {
                        for (int k = 1; k <= remaining && chosen.Count < cap; k++)
                        {
                            int cand = (int)Math.Round(k * (double)cnt / (remaining + 1));
                            cand = Math.Clamp(cand, 1, cnt - 1);
                            if (!chosen.Add(cand))
                            {
                                for (int idx = 1; idx < cnt; idx++)
                                {
                                    if (chosen.Add(idx)) break;
                                }
                            }
                        }
                    }
                }

                var sorted = chosen.ToList();
                sorted.Sort();
                for (int i = 0; i < sorted.Count; i++)
                    res.Add(new CardLocation { RowPosition = rp, CardIndex = sorted[i] });
            }

            if (range == CardUseInfo.MyRow || range == CardUseInfo.AnyRow)
            {
                AddRowSlots(RowPosition.MyRow1, data.MyPlace[0]);
                AddRowSlots(RowPosition.MyRow2, data.MyPlace[1]);
                AddRowSlots(RowPosition.MyRow3, data.MyPlace[2]);
            }
            if (range == CardUseInfo.EnemyRow || range == CardUseInfo.AnyRow)
            {
                AddRowSlots(RowPosition.EnemyRow1, data.EnemyPlace[0]);
                AddRowSlots(RowPosition.EnemyRow2, data.EnemyPlace[1]);
                AddRowSlots(RowPosition.EnemyRow3, data.EnemyPlace[2]);
            }
            return res;
        }

        private static void AddPlacementAction(
            TokenBuilderV2 builder,
            ClientGameData data,
            List<short> actInts,
            List<float> actFloats,
            short kind,
            int primaryTok,
            CardLocation loc,
            short grpId,
            float cardPow,
            float rarityScore)
        {
            short tRow = ToTargetRowId(loc.RowPosition);
            GetRowStats(data, loc.RowPosition, out float rowPts, out int rowCnt, out float rowHaz, out float rowWea, out float rowMax);

            int leftTok = -1, rightTok = -1;
            float leftCrew = 0, rightCrew = 0;
            if (loc.RowPosition.IsOnPlace())
            {
                var row = data.GetRow(loc.RowPosition);
                if (row != null)
                {
                    if (loc.CardIndex - 1 >= 0 && loc.CardIndex - 1 < row.Count)
                    {
                        leftTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex - 1);
                        leftCrew = row[loc.CardIndex - 1]?.CrewCount ?? 0;
                    }
                    if (loc.CardIndex >= 0 && loc.CardIndex < row.Count)
                    {
                        rightTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex);
                        rightCrew = row[loc.CardIndex]?.CrewCount ?? 0;
                    }
                }
            }

            bool isEnemy = IsEnemyZone(loc.RowPosition);
            float afterPlayGe25 = (!isEnemy && (rowPts + cardPow) >= 25f) ? 1f : 0f;

            AddActionRaw(actInts, actFloats, kind, primaryTok, tRow, leftTok, rightTok, grpId,
                rowPts / 50f, rowCnt / 9f, rowHaz, rowWea,
                (loc.CardIndex + 0.5f) / Math.Max(1, rowCnt + 1),
                (leftTok >= 0 && rightTok >= 0) ? 1f : 0f,
                leftCrew / 3f, rightCrew / 3f,
                isEnemy ? 1f : 0f,
                cardPow / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f,
                afterPlayGe25, 1f, 1f, rarityScore);
        }

        private static void AddStandardZones(
            TokenBuilderV2 b,
            ClientGameData data,
            HashSet<(RowPosition, int)> selectableLocs,
            HashSet<(RowPosition, int)> alreadySelectedLocs,
            CardLocation triggerLoc,
            DecisionContext ctx = null,
            short triggerModeHash = 0)
        {
            bool IsSel(RowPosition r, int i) => selectableLocs != null && selectableLocs.Contains((r, i));
            bool IsAlr(RowPosition r, int i) => alreadySelectedLocs != null && alreadySelectedLocs.Contains((r, i));
            bool IsTrg(RowPosition r, int i) => triggerLoc != null && triggerLoc.RowPosition == r && triggerLoc.CardIndex == i;

            // Precompute global & per-row visible max/min board powers for Scorch/Igni/Epidemic/Frost/Fog indicators
            int globalMax = int.MinValue, globalMin = int.MaxValue;
            var myRowMax = new int[3];
            var myRowMin = new int[3];
            var enRowMax = new int[3];
            var enRowMin = new int[3];
            for (int r = 0; r < 3; r++)
            {
                myRowMax[r] = enRowMax[r] = int.MinValue;
                myRowMin[r] = enRowMin[r] = int.MaxValue;
                foreach (var c in data.MyPlace[r])
                {
                    if (c == null || c.Conceal) continue;
                    int p = c.Strength + c.HealthStatus;
                    if (p > globalMax) globalMax = p;
                    if (p < globalMin) globalMin = p;
                    if (p > myRowMax[r]) myRowMax[r] = p;
                    if (p < myRowMin[r]) myRowMin[r] = p;
                }
                foreach (var c in data.EnemyPlace[r])
                {
                    if (c == null || c.Conceal || c.IsCardBack) continue;
                    int p = c.Strength + c.HealthStatus;
                    if (p > globalMax) globalMax = p;
                    if (p < globalMin) globalMin = p;
                    if (p > enRowMax[r]) enRowMax[r] = p;
                    if (p < enRowMin[r]) enRowMin[r] = p;
                }
            }

            // Priority 1: Active stay cards
            for (int i = 0; i < data.MyStay.Count; i++)
            {
                bool isTrg = IsTrg(RowPosition.MyStay, i);
                b.AddLocatedCard(data.MyStay[i], RowPosition.MyStay, i, FeatureSpec.ZoneMyStay,
                    0f, IsSel(RowPosition.MyStay, i), IsAlr(RowPosition.MyStay, i), isTrg, false,
                    modeHashOverride: isTrg ? triggerModeHash : (short)0);
            }

            // Priority 2: My hand + leaders
            for (int i = 0; i < data.MyHandCard.Count; i++)
                b.AddLocatedCard(data.MyHandCard[i], RowPosition.MyHand, i, FeatureSpec.ZoneMyHand,
                    (i + 0.5f) / Math.Max(1, data.MyHandCard.Count),
                    IsSel(RowPosition.MyHand, i), IsAlr(RowPosition.MyHand, i), IsTrg(RowPosition.MyHand, i), false);

            if (data.IsMyLeader && data.MyLeader != null && data.MyLeader.Count > 0)
                b.AddLocatedCard(data.MyLeader[0], RowPosition.MyLeader, 0, FeatureSpec.ZoneMyLeader,
                    0f, IsSel(RowPosition.MyLeader, 0), IsAlr(RowPosition.MyLeader, 0), IsTrg(RowPosition.MyLeader, 0), false);

            if (data.IsEnemyLeader && data.EnemyLeader != null && data.EnemyLeader.Count > 0)
                b.AddLocatedCard(data.EnemyLeader[0], RowPosition.EnemyLeader, 0, FeatureSpec.ZoneEnemyLeader,
                    0f, IsSel(RowPosition.EnemyLeader, 0), IsAlr(RowPosition.EnemyLeader, 0), IsTrg(RowPosition.EnemyLeader, 0), false);

            // Priority 3: All 6 board rows with exact max/min alignment flags
            for (int r = 0; r < 3; r++)
            {
                var rp = MyRows[r];
                short z = (short)(FeatureSpec.ZoneMyRow1 + r);
                var row = data.MyPlace[r];
                for (int i = 0; i < row.Count; i++)
                {
                    var c = row[i];
                    bool vis = c != null && !c.Conceal;
                    int p = vis ? (c.Strength + c.HealthStatus) : int.MinValue;
                    bool isTrg = IsTrg(rp, i);
                    b.AddLocatedCard(c, rp, i, z, (i + 0.5f) / Math.Max(1, row.Count),
                        IsSel(rp, i), IsAlr(rp, i), isTrg, false,
                        isGlobalMax: vis && p == globalMax,
                        isGlobalMin: vis && p == globalMin,
                        isRowMax: vis && p == myRowMax[r],
                        isRowMin: vis && p == myRowMin[r],
                        modeHashOverride: (ctx != null && ctx.EncoderRev >= 2 && isTrg) ? triggerModeHash : (short)0);
                }
            }
            for (int r = 0; r < 3; r++)
            {
                var rp = EnemyRows[r];
                short z = (short)(FeatureSpec.ZoneEnemyRow1 + r);
                var row = data.EnemyPlace[r];
                for (int i = 0; i < row.Count; i++)
                {
                    var c = row[i];
                    bool mask = c == null || c.Conceal || c.IsCardBack;
                    int p = !mask ? (c.Strength + c.HealthStatus) : int.MinValue;
                    b.AddLocatedCard(c, rp, i, z, (i + 0.5f) / Math.Max(1, row.Count),
                        IsSel(rp, i), IsAlr(rp, i), IsTrg(rp, i), mask,
                        isGlobalMax: !mask && p == globalMax,
                        isGlobalMin: !mask && p == globalMin,
                        isRowMax: !mask && p == enRowMax[r],
                        isRowMin: !mask && p == enRowMin[r]);
                }
            }

            // Priority 4: Revealed or selectable enemy hand cards
            for (int i = 0; i < data.EnemyHandCard.Count; i++)
            {
                var c = data.EnemyHandCard[i];
                bool sel = IsSel(RowPosition.EnemyHand, i);
                bool revealed = c != null && c.IsReveal && !c.IsCardBack;
                if (revealed || sel)
                {
                    b.AddLocatedCard(c, RowPosition.EnemyHand, i, FeatureSpec.ZoneEnemyHandPub,
                        (i + 0.5f) / Math.Max(1, data.EnemyHandCard.Count),
                        sel, IsAlr(RowPosition.EnemyHand, i), IsTrg(RowPosition.EnemyHand, i), !revealed);
                }
            }

            // Priority 5: Graveyards (expanded to 24 each so mid/late game resurrection & counting stay intact)
            int myCemStart = Math.Max(0, data.MyCemetery.Count - 24);
            for (int i = myCemStart; i < data.MyCemetery.Count; i++)
                b.AddCardToken(data.MyCemetery[i], FeatureSpec.ZoneMyCemetery, 0f, false, false, false, false, 0);

            int enCemStart = Math.Max(0, data.EnemyCemetery.Count - 24);
            for (int i = enCemStart; i < data.EnemyCemetery.Count; i++)
                b.AddCardToken(data.EnemyCemetery[i], FeatureSpec.ZoneEnemyCemetery, 0f, false, false, false, false, 0);

            // Priority 6: Full unordered remaining deck (sorted by CardId so draw order is NEVER leaked)
            if (data.MyDeck != null && data.MyDeck.Count > 0)
            {
                var sortedDeck = data.MyDeck
                    .Where(c => c != null && !string.IsNullOrEmpty(c.CardId))
                    .OrderBy(c => c.CardId, StringComparer.Ordinal)
                    .Take(28);
                foreach (var c in sortedDeck)
                    b.AddCardToken(c, FeatureSpec.ZoneMyDeck, 0f, false, false, false, false, 0);
            }
        }

        private static EncodedDecision FinalizeDecision(
            DecisionContext ctx,
            TokenBuilderV2 pubBuilder,
            short decType,
            short triggerCardIdx,
            short menuTitleId,
            int selectRemaining,
            bool isCanOver,
            int splashRange,
            bool isCoinBid,
            int actLen,
            List<short> actInts,
            List<float> actFloats)
        {
            var data = ctx.Data;
            int facPair = ((int)ctx.MyFaction & 7) * 8 + ((int)ctx.EnemyFaction & 7);

            string myLeaderId = (data.MyLeader != null && data.MyLeader.Count > 0 && data.MyLeader[0] != null)
                ? data.MyLeader[0].CardId
                : (ctx.EncoderRev >= 2 ? ctx.MyLeaderCardId : null);
            short myLeaderIdx = !string.IsNullOrEmpty(myLeaderId)
                ? CardVocab.Instance.GetIndex(myLeaderId) : CardVocab.PadIdx;
            string enLeaderId = (data.EnemyLeader != null && data.EnemyLeader.Count > 0 && data.EnemyLeader[0] != null)
                ? data.EnemyLeader[0].CardId
                : (ctx.EncoderRev >= 2 ? ctx.EnemyLeaderCardId : null);
            short enLeaderIdx = !string.IsNullOrEmpty(enLeaderId)
                ? CardVocab.Instance.GetIndex(enLeaderId) : CardVocab.PadIdx;
            short enLastIdx = !string.IsNullOrEmpty(ctx.EnemyLastPlayedCardId)
                ? CardVocab.Instance.GetIndex(ctx.EnemyLastPlayedCardId) : CardVocab.PadIdx;
            short enPrevIdx = !string.IsNullOrEmpty(ctx.EnemyPrevPlayedCardId)
                ? CardVocab.Instance.GetIndex(ctx.EnemyPrevPlayedCardId) : CardVocab.PadIdx;

            var gInts = new short[FeatureSpecV2.GlobalIntDim]
            {
                decType,
                triggerCardIdx,
                menuTitleId,
                (short)Math.Clamp(facPair, 0, 63),
                myLeaderIdx,
                enLeaderIdx,
                enLastIdx,
                enPrevIdx,
            };

            var g = new float[FeatureSpecV2.GlobalFloatDim];
            int roundIdx = Math.Clamp(ctx.SmallRound - 1, 0, 2);
            g[roundIdx] = 1f;
            g[3] = data.MyWinCount;
            g[4] = data.EnemyWinCount;
            bool mustWin = ctx.SmallRound >= 3 || data.EnemyWinCount >= 1;
            g[5] = mustWin ? 1f : 0f;
            g[6] = (ctx.SmallRound == 2 && data.MyWinCount == 1 && data.EnemyWinCount == 0) ? 1f : 0f;

            int myTot = data.MyRow1Point + data.MyRow2Point + data.MyRow3Point;
            int enTot = data.EnemyRow1Point + data.EnemyRow2Point + data.EnemyRow3Point;
            // Include pending R1 coin-balance card (70014) sitting in Blue Coin's graveyard until double-pass
            if (ctx.SmallRound == 1 && ctx.BalancePoint != 0)
            {
                if (ctx.IsBlueCoin && !HasCardOnPlace(data.MyPlace, "70014"))
                    myTot += ctx.BalancePoint;
                else if (!ctx.IsBlueCoin && !HasCardOnPlace(data.EnemyPlace, "70014"))
                    enTot += ctx.BalancePoint;
            }
            int diff = myTot - enTot;
            g[7] = myTot / 100f;
            g[8] = enTot / 100f;
            g[9] = Math.Clamp(diff / 50f, -4f, 4f);
            g[10] = MathF.Tanh(diff / 15f);
            g[11] = diff > 0 ? 1f : (diff < 0 ? -1f : 0f);

            int myPlayable = data.MyHandCard.Count + (data.IsMyLeader ? 1 : 0);
            int enPlayable = ctx.EncoderRev >= 2 ? data.EnemyHandCount : (data.EnemyHandCount + (data.IsEnemyLeader ? 1 : 0));
            g[12] = myPlayable / 10f;
            g[13] = enPlayable / 10f;
            g[14] = (myPlayable - enPlayable) / 5f;
            g[15] = data.MyDeckCount / 25f;
            g[16] = data.EnemyDeckCount / 25f;
            g[17] = data.MyCemeteryCount / 25f;
            g[18] = data.EnemyCemeteryCount / 25f;
            g[19] = data.IsMyLeader ? 1f : 0f;
            g[20] = data.IsEnemyLeader ? 1f : 0f;
            g[21] = data.IsMyPlayerPass ? 1f : 0f;
            g[22] = data.IsEnemyPlayerPass ? 1f : 0f;
            g[23] = ctx.IsBlueCoin ? 1f : 0f;
            g[24] = ctx.BalancePoint / 15f;
            g[25] = Math.Clamp(selectRemaining / 5f, 0f, 3f);
            g[26] = isCanOver ? 1f : 0f;
            g[27] = splashRange / 3f;
            g[28] = ctx.TurnInRound / 20f;

            g[29] = data.MyRow1Point / 50f;
            g[30] = data.MyRow2Point / 50f;
            g[31] = data.MyRow3Point / 50f;
            g[32] = data.EnemyRow1Point / 50f;
            g[33] = data.EnemyRow2Point / 50f;
            g[34] = data.EnemyRow3Point / 50f;

            int myBoardCnt = 0, enBoardCnt = 0;
            float myMaxBoard = 0f, enMaxBoard = 0f;
            int myCarry = 0, enCarry = 0;
            float myWeatherTick = 0f, enWeatherTick = 0f;
            int myIgniRows = 0, enIgniRows = 0;
            int mySpiesOnEnemy = 0, enSpiesOnMy = 0;
            int myConcealCnt = 0, enConcealCnt = 0;
            int globalMaxPow = 0, globalMaxMy = 0, globalMaxEn = 0;

            int[] myRowPts = { data.MyRow1Point, data.MyRow2Point, data.MyRow3Point };
            int[] enRowPts = { data.EnemyRow1Point, data.EnemyRow2Point, data.EnemyRow3Point };

            for (int r = 0; r < 3; r++)
            {
                int mc = data.MyPlace[r].Count;
                int ec = data.EnemyPlace[r].Count;
                myBoardCnt += mc;
                enBoardCnt += ec;
                g[35 + r] = mc / 9f;
                g[38 + r] = ec / 9f;
                g[41 + r] = ObservationEncoder.WeatherSign(data.MyRowStatus[r]);
                g[44 + r] = ObservationEncoder.WeatherSign(data.EnemyRowStatus[r]);
                g[47 + r] = (int)data.MyRowStatus[r] / 12f;
                g[50 + r] = (int)data.EnemyRowStatus[r] / 12f;

                if (myRowPts[r] >= 25) myIgniRows++;
                if (enRowPts[r] >= 25) enIgniRows++;

                myWeatherTick += EstimateWeatherTick(data.MyRowStatus[r], mc);
                enWeatherTick += EstimateWeatherTick(data.EnemyRowStatus[r], ec);

                foreach (var c in data.MyPlace[r])
                {
                    if (c == null) continue;
                    int p = c.Strength + c.HealthStatus;
                    if (!c.Conceal && p > myMaxBoard) myMaxBoard = p;
                    if (c.IsResilience) myCarry += ctx.EncoderRev >= 2 ? (c.Strength + Math.Min(0, c.HealthStatus)) : c.Strength;
                    if (c.IsSpying) enSpiesOnMy++;
                    if (c.Conceal) myConcealCnt++;
                    if (!c.Conceal)
                    {
                        if (p > globalMaxPow) { globalMaxPow = p; globalMaxMy = 1; globalMaxEn = 0; }
                        else if (p == globalMaxPow && globalMaxPow > 0) globalMaxMy++;
                    }
                }
                foreach (var c in data.EnemyPlace[r])
                {
                    if (c == null) continue;
                    if (c.Conceal || c.IsCardBack) { enConcealCnt++; continue; }
                    int p = c.Strength + c.HealthStatus;
                    if (p > enMaxBoard) enMaxBoard = p;
                    if (c.IsResilience) enCarry += ctx.EncoderRev >= 2 ? (c.Strength + Math.Min(0, c.HealthStatus)) : c.Strength;
                    if (c.IsSpying) mySpiesOnEnemy++;
                    if (p > globalMaxPow) { globalMaxPow = p; globalMaxMy = 0; globalMaxEn = 1; }
                    else if (p == globalMaxPow && globalMaxPow > 0) globalMaxEn++;
                }
            }

            float handUnitSum = 0f, handMaxUnit = 0f, handMinUnit = 999f;
            int handSpecials = 0, handGolds = 0, handSilvers = 0, myRevHand = 0;
            foreach (var c in data.MyHandCard)
            {
                if (c == null) continue;
                if (c.IsReveal) myRevHand++;
                if (c.Group == Group.Gold) handGolds++;
                else if (c.Group == Group.Silver) handSilvers++;
                if (c.Type == CardType.Unit)
                {
                    float p = c.Strength + c.HealthStatus;
                    handUnitSum += p;
                    if (p > handMaxUnit) handMaxUnit = p;
                    if (p < handMinUnit) handMinUnit = p;
                }
                else handSpecials++;
            }
            if (handMinUnit > 900f) handMinUnit = 0f;

            g[53] = handUnitSum / 50f;
            g[54] = handMaxUnit / 20f;
            g[55] = handSpecials / 5f;
            g[56] = myMaxBoard / 25f;
            g[57] = enMaxBoard / 25f;
            g[58] = (myMaxBoard - enMaxBoard) / 20f;
            g[59] = isCoinBid ? 1f : 0f;
            g[60] = ctx.MulliganRemaining / 3f;
            g[61] = myBoardCnt / 18f;
            g[62] = enBoardCnt / 18f;
            g[63] = (data.MyWinCount == 1 && data.EnemyWinCount == 0 && diff == 0 && data.IsEnemyPlayerPass) ? 1f : 0f;

            // V2 extended public tactical & card-counting summary [64..95]
            g[64] = (ctx.SmallRound == 2 && data.EnemyWinCount >= 1 && data.IsEnemyPlayerPass && myTot == 0 && enTot == 0) ? 1f : 0f;
            // M9 fix: exclude concealed ally ambushes (e.g. Toruviel) that flip points after pass
            g[65] = (ctx.SmallRound == 2 && data.EnemyWinCount >= 1 && data.IsEnemyPlayerPass && myTot <= enTot && myConcealCnt == 0) ? 1f : 0f;
            g[66] = ctx.R1WinnerMe;
            g[67] = ctx.WentFirstThisRound ? 1f : 0f;

            // Publicly seen enemy Golds / Silvers / Coppers (board + cemetery + revealed hand + banished)
            int enSeenG = ctx.EnemyBanishedGolds, enSeenS = ctx.EnemyBanishedSilvers, enSeenC = ctx.EnemyBanishedCoppers;
            int enRevHand = 0;
            void CountEnCard(CardStatus c)
            {
                if (c == null || c.Conceal || c.IsCardBack || string.IsNullOrEmpty(c.CardId)) return;
                if (ctx.EncoderRev >= 2 && c.CardId == CardId.LandOfAThousandFables) return;
                if (c.Group == Group.Gold) enSeenG++;
                else if (c.Group == Group.Silver) enSeenS++;
                else if (c.Group == Group.Copper) enSeenC++;
            }
            for (int r = 0; r < 3; r++)
                foreach (var c in data.EnemyPlace[r]) CountEnCard(c);
            foreach (var c in data.EnemyCemetery) CountEnCard(c);
            foreach (var c in data.EnemyHandCard)
            {
                if (c != null && c.IsReveal && !c.IsCardBack) { enRevHand++; CountEnCard(c); }
            }
            // Note: Spies enemy played onto my board count toward enemy's seen cards if they originated from enemy
            // (approximate via cemetery/board; exact enough and strictly fair)

            g[68] = Math.Clamp(enSeenG / 4f, 0f, 1.5f);
            g[69] = Math.Clamp((4 - enSeenG) / 4f, 0f, 1f);
            g[70] = Math.Clamp(enSeenS / 6f, 0f, 1.5f);
            g[71] = Math.Clamp((6 - enSeenS) / 6f, 0f, 1f);
            g[72] = Math.Clamp(enSeenC / 15f, 0f, 1.5f);

            // Exact live MyDeck tutor summary (Royal Decree, Marching Orders, ADC, Vilgefortz, etc.)
            int dkGoldUnits = 0, dkGolds = 0, dkSilvers = 0, dkSpecials = 0;
            float dkMaxUnit = 0f, dkMinUnit = 999f;
            if (data.MyDeck != null)
            {
                foreach (var c in data.MyDeck)
                {
                    if (c == null || string.IsNullOrEmpty(c.CardId)) continue;
                    if (c.Group == Group.Gold)
                    {
                        dkGolds++;
                        if (c.Type == CardType.Unit) dkGoldUnits++;
                    }
                    else if (c.Group == Group.Silver) dkSilvers++;
                    if (c.Type == CardType.Unit)
                    {
                        float p = c.Strength + c.HealthStatus;
                        if (p > dkMaxUnit) dkMaxUnit = p;
                        if (p < dkMinUnit) dkMinUnit = p;
                    }
                    else dkSpecials++;
                }
            }
            if (dkMinUnit > 900f) dkMinUnit = 0f;

            g[73] = dkGoldUnits / 4f;
            g[74] = dkGolds / 4f;
            g[75] = dkSilvers / 6f;
            g[76] = dkSpecials / 10f;
            g[77] = dkMaxUnit / 20f;
            g[78] = dkMinUnit / 20f;
            g[79] = handGolds / 4f;
            g[80] = handSilvers / 6f;
            g[81] = handMinUnit / 20f;
            g[82] = Math.Clamp(myCarry / 20f, 0f, 3f);
            g[83] = Math.Clamp(enCarry / 20f, 0f, 3f);
            g[84] = Math.Clamp(myWeatherTick / 10f, -2f, 2f);
            g[85] = Math.Clamp(enWeatherTick / 10f, -2f, 2f);
            g[86] = enIgniRows / 3f;
            g[87] = myIgniRows / 3f;
            g[88] = globalMaxPow == 0 ? 0f : (globalMaxMy > 0 && globalMaxEn == 0 ? 1f : (globalMaxEn > 0 && globalMaxMy == 0 ? -1f : 0f));
            g[89] = Math.Clamp((globalMaxMy + globalMaxEn) / 4f, 0f, 2f);
            g[90] = Math.Clamp(enSpiesOnMy / 4f, 0f, 2f);
            g[91] = Math.Clamp(mySpiesOnEnemy / 4f, 0f, 2f);
            g[92] = enRevHand / 10f;
            g[93] = myRevHand / 10f;
            g[94] = myConcealCnt / 3f;
            g[95] = enConcealCnt / 3f;

            // V3 canonical chronological public play history tokens (Zone 18, newest up to 36 events, strictly causal)
            if (ctx.IncludeHistory && ctx.PublicHistory != null && ctx.PublicHistory.Count > 0)
            {
                var hist = ctx.PublicHistory;
                int total = hist.Count;
                int start = Math.Max(0, total - FeatureSpecV2.MaxHistoryTokens);
                int nHist = total - start;
                for (int k = 0; k < nHist; k++)
                {
                    var ev = hist[start + k];
                    pubBuilder.AddHistoryToken(ev, ctx.MySeat, ctx.SmallRound, k, nHist);
                }
            }

            // Privileged tokens (training ONLY): opponent's current hand (zone 16) + unordered remaining deck (zone 17)
            int privLen = 0;
            short[] privInts = Array.Empty<short>();
            float[] privFloats = Array.Empty<float>();
            if (ctx.PrivilegedProvider != null)
            {
                var (enHand, enDeck) = ctx.PrivilegedProvider();
                var pb = new TokenBuilderV2(FeatureSpecV2.MaxPrivTokens);
                if (enHand != null)
                {
                    foreach (var gc in enHand)
                        if (gc?.Status != null)
                            pb.AddCardToken(gc.Status, FeatureSpec.ZonePrivEnemyHand, 0f, false, false, false, false, 0);
                }
                if (enDeck != null)
                {
                    var sortedEnDeck = enDeck
                        .Where(gc => gc?.Status != null && !string.IsNullOrEmpty(gc.Status.CardId))
                        .OrderBy(gc => gc.Status.CardId, StringComparer.Ordinal);
                    foreach (var gc in sortedEnDeck)
                        pb.AddCardToken(gc.Status, FeatureSpec.ZonePrivEnemyDeck, 0f, false, false, false, false, 0);
                }
                privLen = pb.Count;
                privInts = pb.ToIntsArray();
                privFloats = pb.ToFloatsArray();
            }

            return new EncodedDecision
            {
                GlobalInts = gInts,
                GlobalFloats = g,
                PubLen = pubBuilder.Count,
                PubInts = pubBuilder.ToIntsArray(),
                PubFloats = pubBuilder.ToFloatsArray(),
                PrivLen = privLen,
                PrivInts = privInts,
                PrivFloats = privFloats,
                ActLen = actLen,
                ActInts = actInts.ToArray(),
                ActFloats = actFloats.ToArray(),
            };
        }

        private static float EstimateWeatherTick(RowStatus st, int rowUnitCount)
        {
            if (st == RowStatus.None || rowUnitCount <= 0) return 0f;
            return st switch
            {
                RowStatus.GoldenFroth => Math.Min(rowUnitCount, 2) * 1f,
                RowStatus.FullMoon => 2f,
                RowStatus.TorrentialRain => Math.Min(rowUnitCount, 2) * -1f,
                RowStatus.BitingFrost or RowStatus.ImpenetrableFog or RowStatus.RaghNarRoog or RowStatus.KorathiHeatwave or RowStatus.BloodMoon => -2f,
                RowStatus.SkelligeStorm => -Math.Min(rowUnitCount, 3) * 1.5f,
                RowStatus.DragonDream => 0f,
                _ => -2f,
            };
        }

        private static void AddActionRaw(
            List<short> ints, List<float> floats,
            short kind, int primaryTok, short targetRow, int leftNbr, int rightNbr, short cardGroupId,
            float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7,
            float f8, float f9, float f10, float f11, float f12, float f13, float f14, float f15)
        {
            ints.Add(kind);
            ints.Add((short)primaryTok);
            ints.Add(targetRow);
            ints.Add((short)leftNbr);
            ints.Add((short)rightNbr);
            ints.Add(cardGroupId);

            floats.Add(f0); floats.Add(f1); floats.Add(f2); floats.Add(f3);
            floats.Add(f4); floats.Add(f5); floats.Add(f6); floats.Add(f7);
            floats.Add(f8); floats.Add(f9); floats.Add(f10); floats.Add(f11);
            floats.Add(f12); floats.Add(f13); floats.Add(f14); floats.Add(f15);
        }

        private static short ResolveCardIdxAt(ClientGameData data, CardLocation loc)
        {
            var c = SafeGetCard(data, loc);
            if (c == null || string.IsNullOrEmpty(c.CardId)) return 0;
            return CardVocab.Instance.GetIndex(c.CardId);
        }

        private static CardStatus SafeGetCard(ClientGameData data, CardLocation loc)
        {
            if (loc == null) return null;
            var row = data.GetRow(loc.RowPosition);
            if (row == null || loc.CardIndex < 0 || loc.CardIndex >= row.Count) return null;
            return row[loc.CardIndex];
        }

        private static short ToTargetRowId(RowPosition rp) => rp switch
        {
            RowPosition.MyRow1 => FeatureSpec.TargetMyRow1,
            RowPosition.MyRow2 => FeatureSpec.TargetMyRow2,
            RowPosition.MyRow3 => FeatureSpec.TargetMyRow3,
            RowPosition.EnemyRow1 => FeatureSpec.TargetEnemyRow1,
            RowPosition.EnemyRow2 => FeatureSpec.TargetEnemyRow2,
            RowPosition.EnemyRow3 => FeatureSpec.TargetEnemyRow3,
            _ => FeatureSpec.TargetNone,
        };

        private static bool IsEnemyZone(RowPosition rp) =>
            rp == RowPosition.EnemyRow1 || rp == RowPosition.EnemyRow2 || rp == RowPosition.EnemyRow3 ||
            rp == RowPosition.EnemyHand || rp == RowPosition.EnemyLeader || rp == RowPosition.EnemyCemetery;

        private static void GetRowStats(
            ClientGameData data, RowPosition rp,
            out float pts, out int cnt, out float haz, out float wea, out float maxUnit)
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
            var row = enemy ? data.EnemyPlace[idx] : data.MyPlace[idx];
            var st = enemy ? data.EnemyRowStatus[idx] : data.MyRowStatus[idx];
            pts = enemy
                ? (idx == 0 ? data.EnemyRow1Point : idx == 1 ? data.EnemyRow2Point : data.EnemyRow3Point)
                : (idx == 0 ? data.MyRow1Point : idx == 1 ? data.MyRow2Point : data.MyRow3Point);
            cnt = row.Count;
            haz = ObservationEncoder.WeatherSign(st);
            wea = (int)st / 12f;
            foreach (var c in row)
            {
                if (c != null && (!enemy || (!c.Conceal && !c.IsCardBack)))
                    maxUnit = MathF.Max(maxUnit, c.Strength + c.HealthStatus);
            }
        }

        private static short ClassifyMenuTitle(string title, int encoderRev = 1)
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
            if (encoderRev >= 2 && title.Contains("选择两个选项")) return 52;
            uint h = Fnv1a(title);
            return (short)(12 + (h % 52));
        }

        private static bool HasCardOnPlace(IList<CardStatus>[] place, string cardId)
        {
            if (place == null) return false;
            for (int r = 0; r < place.Length; r++)
            {
                var row = place[r];
                if (row == null) continue;
                for (int i = 0; i < row.Count; i++)
                    if (row[i] != null && string.Equals(row[i].CardId, cardId, StringComparison.Ordinal))
                        return true;
            }
            return false;
        }

        private static bool IsEnemyMenuOption(CardStatus card)
        {
            if (card == null) return false;
            if (card.IsCardBack) return true;
            return card.CardRow is RowPosition.EnemyCemetery
                or RowPosition.EnemyHand
                or RowPosition.EnemyDeck
                or RowPosition.EnemyRow1
                or RowPosition.EnemyRow2
                or RowPosition.EnemyRow3
                or RowPosition.EnemyStay
                or RowPosition.EnemyLeader;
        }

        internal static short ComputeMenuModeHash(CardStatus card, bool isCoinBid)
        {
            if (card == null || card.IsCardBack) return 0;
            if (isCoinBid)
            {
                int v = Math.Clamp(card.Strength + 10, 1, 255);
                return (short)v;
            }
            if (string.IsNullOrEmpty(card.CardId) || !GwentMap.CardMap.TryGetValue(card.CardId, out var baseInfo))
                return 0;
            bool diffInfo = !string.Equals(card.Info, baseInfo.Info, StringComparison.Ordinal);
            bool diffName = !string.Equals(card.Name, baseInfo.Name, StringComparison.Ordinal);
            if (!diffInfo && !diffName) return 0;
            uint h = Fnv1a((card.Name ?? "") + "|" + (card.Info ?? ""));
            return (short)(1 + (h % 255));
        }

        private static uint Fnv1a(string s)
        {
            uint h = 2166136261u;
            foreach (char c in s) { h ^= c; h *= 16777619u; }
            return h;
        }

        private sealed class TokenBuilderV2
        {
            private readonly int _cap;
            private readonly List<short> _ints;
            private readonly List<float> _floats;
            private readonly Dictionary<(RowPosition, int), int> _locMap = new();

            public int Count { get; private set; }

            public TokenBuilderV2(int cap = FeatureSpecV2.MaxPubTokens)
            {
                _cap = cap;
                _ints = new List<short>(Math.Min(cap, 72) * FeatureSpecV2.TokIntDim);
                _floats = new List<float>(Math.Min(cap, 72) * FeatureSpecV2.TokFloatDim);
            }

            public int GetTokenIndex(RowPosition rp, int cardIndex) =>
                _locMap.TryGetValue((rp, cardIndex), out int idx) ? idx : -1;

            public int AddLocatedCard(
                CardStatus card, RowPosition rp, int cardIdx, short zoneId,
                float posNorm, bool isSelectable, bool isAlreadySelected, bool isTriggerSource, bool maskHidden,
                bool isGlobalMax = false, bool isGlobalMin = false, bool isRowMax = false, bool isRowMin = false,
                short modeHashOverride = 0)
            {
                int idx = AddCardToken(card, zoneId, posNorm, isSelectable, isAlreadySelected, isTriggerSource, maskHidden, modeHashOverride,
                    isGlobalMax, isGlobalMin, isRowMax, isRowMin);
                if (idx >= 0) _locMap[(rp, cardIdx)] = idx;
                return idx;
            }

            public int AddCardToken(
                CardStatus card, short zoneId, float posNorm,
                bool isSelectable, bool isAlreadySelected, bool isTriggerSource, bool maskHidden, short modeHashOverride,
                bool isGlobalMax = false, bool isGlobalMin = false, bool isRowMax = false, bool isRowMin = false)
            {
                if (Count >= _cap) return -1;
                int idx = Count++;

                short cIdx = CardVocab.UnknownIdx;
                short fac = 0, grp = 0, typ = 0;
                float curPow = 0, baseStr = 0, hpStat = 0, armor = 0, cd = 0, isCd = 0, crew = 0;
                float locked = 0, spying = 0, resil = 0, shield = 0, doomed = 0, immune = 0, conceal = 0, reveal = 0, dwSpy = 0;

                if (card != null && !maskHidden && !string.IsNullOrEmpty(card.CardId))
                {
                    cIdx = CardVocab.Instance.GetIndex(card.CardId);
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
                    conceal = card.Conceal || card.IsCardBack ? 1f : 0f;
                    fac = (short)Math.Clamp((int)card.DeckFaction, 0, 7);
                }

                _ints.Add(cIdx);
                _ints.Add(zoneId);
                _ints.Add(fac);
                _ints.Add(grp);
                _ints.Add(typ);
                _ints.Add(modeHashOverride);

                _floats.Add(curPow);
                _floats.Add(baseStr);
                _floats.Add(hpStat);
                _floats.Add(armor);
                _floats.Add(cd);
                _floats.Add(isCd);
                _floats.Add(crew);
                _floats.Add(locked);
                _floats.Add(spying);
                _floats.Add(resil);
                _floats.Add(shield);
                _floats.Add(doomed);
                _floats.Add(immune);
                _floats.Add(conceal);
                _floats.Add(reveal);
                _floats.Add(posNorm);
                _floats.Add(isSelectable ? 1f : 0f);
                _floats.Add(isAlreadySelected ? 1f : 0f);
                _floats.Add(isTriggerSource ? 1f : 0f);
                _floats.Add(dwSpy);
                _floats.Add(isGlobalMax ? 1f : 0f);
                _floats.Add(isGlobalMin ? 1f : 0f);
                _floats.Add(isRowMax ? 1f : 0f);
                _floats.Add(isRowMin ? 1f : 0f);

                return idx;
            }

            public int AddHistoryToken(in PublicTurnEvent ev, int mySeat, int curRound, int idxInWindow, int windowLen)
            {
                if (Count >= _cap) return -1;
                int idx = Count++;

                bool concealedOrPass = ev.Kind == PublicEventKind.Pass
                    || ev.Kind == PublicEventKind.ConcealedPlay
                    || string.IsNullOrEmpty(ev.CardId);
                short cIdx = concealedOrPass ? CardVocab.UnknownIdx : CardVocab.Instance.GetIndex(ev.CardId);
                short fac = (short)Math.Clamp((int)ev.Faction, 0, 7);
                short grp = concealedOrPass ? (short)0 : (short)Math.Clamp((int)ev.Group, 0, 5);
                short typ = concealedOrPass ? (short)0 : (short)Math.Clamp((int)ev.CardType, 0, 3);
                short kindHash = (short)Math.Clamp((int)ev.Kind, 0, 255);

                _ints.Add(cIdx);
                _ints.Add(FeatureSpecV2.ZoneHistoryPlay);
                _ints.Add(fac);
                _ints.Add(grp);
                _ints.Add(typ);
                _ints.Add(kindHash);

                float powNorm = concealedOrPass ? 0f : Math.Clamp(ev.EffectivePower / 20f, -2f, 6f);
                float isMe = (ev.ActorSeat == mySeat) ? 1f : -1f;
                float roundNorm = ev.Round / 3f;
                float turnNorm = Math.Clamp(ev.TurnInRound / 20f, 0f, 1.5f);
                float chronoPos = (idxInWindow + 0.5f) / Math.Max(1, windowLen);
                float recency = (windowLen - 1 - idxInWindow) / (float)FeatureSpecV2.MaxHistoryTokens;
                float sameRound = (ev.Round == curRound) ? 1f : 0f;
                float seatDiffBefore = Math.Clamp(((mySeat == 0 ? ev.ScoreDiffP0 : -ev.ScoreDiffP0) / 40f), -2f, 2f);
                float actorHand = Math.Clamp(ev.ActorHandBefore / 11f, 0f, 1.5f);
                float otherHand = Math.Clamp(ev.OtherHandBefore / 11f, 0f, 1.5f);

                _floats.Add(powNorm);
                _floats.Add(isMe);
                _floats.Add(roundNorm);
                _floats.Add(turnNorm);
                _floats.Add(chronoPos);
                _floats.Add(recency);
                _floats.Add(sameRound);
                _floats.Add(seatDiffBefore);
                _floats.Add(actorHand);
                _floats.Add(otherHand);
                _floats.Add(ev.Kind == PublicEventKind.Pass ? 1f : 0f);
                _floats.Add(ev.Kind == PublicEventKind.PlayLeader ? 1f : 0f);
                _floats.Add(ev.Kind == PublicEventKind.PlayChain ? 1f : 0f);
                _floats.Add(ev.Kind == PublicEventKind.ConcealedPlay ? 1f : 0f);
                _floats.Add(ev.Kind == PublicEventKind.Discard ? 1f : 0f);
                _floats.Add(ev.TargetRow >= 0 ? (ev.TargetRow + 1f) / 3f : 0f);
                _floats.Add(ev.IsForcedPass ? 1f : 0f);
                // Pad remaining 7 float slots to TokFloatDim = 24
                _floats.Add(0f); _floats.Add(0f); _floats.Add(0f); _floats.Add(0f);
                _floats.Add(0f); _floats.Add(0f); _floats.Add(0f);

                return idx;
            }

            public short[] ToIntsArray() => _ints.ToArray();
            public float[] ToFloatsArray() => _floats.ToArray();
        }
    }
}
