// Server-side V5.0 Observation & Action Encoder + strictly fair PublicStateTrackerV5.
// Byte-for-byte logic-identical mirror of tools/GwentSim/Core/ObservationEncoderV5.cs
// and tools/GwentSim/Core/PublicStateTrackerV5.cs.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Alsein.Extensions;
using Cynthia.Card;
using Cynthia.Card.Server;

namespace Cynthia.Card.Server.AI.V5
{
    public sealed class CardVocabV5
    {
        public const short PadIdx = 0;
        public const short UnknownIdx = 1;

        private static readonly Lazy<CardVocabV5> _instance = new Lazy<CardVocabV5>(() => new CardVocabV5());
        public static CardVocabV5 Instance => _instance.Value;

        public IReadOnlyList<string> IdList { get; }
        private readonly Dictionary<string, short> _idToIndex;

        public int VocabSize => IdList.Count;

        private CardVocabV5()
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

    public static class FeatureSpecV5
    {
        public const int ProtocolVersion = 5;
        public const uint ShardMagic = 0x35564447; // "GDV5"

        public const int GlobalIntDim = 10;
        public const int GlobalFloatDim = 96;

        public const int TokIntDim = 8;
        public const int TokFloatDim = 28;

        public const int ActIntDim = 7;
        public const int ActFloatDim = 16;

        public const int CardMetaDim = 244;
        public const int MenuTitleVocabCapacity = 64;
        public const int ModalOptionVocabCapacity = 128;
        public const int NumZones = 22;

        public const int MaxPubTokens = 224;
        public const int MaxHistoryTokens = 32;
        public const int MaxPrivTokens = 56;
        public const int MaxActions = 320;

        // Decision types (global_ints[0])
        public const short DecPlayOrPass = 0;
        public const short DecMulligan = 1;
        public const short DecSelectPlace = 2;
        public const short DecSelectMenu = 3;
        public const short DecSelectRow = 4;
        public const short DecPlayCard = 5;

        // Zone IDs (tok_ints[1]) — 0..20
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
        public const short ZoneHistoryEvent = 18;
        public const short ZoneRowStatus = 19;
        public const short ZonePrivEnemyAmbush = 20;

        // Visibility / Ownership tags (tok_ints[6]) — 0..5
        public const short VisOwnerMyNormal = 0;
        public const short VisOwnerEnemyVisible = 1;
        public const short VisOwnerEnemyHidden = 2;
        public const short VisOwnerEnemyHandRevealed = 3;
        public const short VisOwnerEnemyHandBounced = 4;
        public const short VisOwnerMyConcealed = 5;

        // Deck order buckets (tok_ints[7] for ZoneMyDeck) — 0..5
        public const short DeckOrderUnordered = 0;
        public const short DeckOrderTop1 = 1;
        public const short DeckOrderTop2 = 2;
        public const short DeckOrderTop3 = 3;
        public const short DeckOrderBottom1 = 4;
        public const short DeckOrderBottom2 = 5;

        // Action kinds (act_ints[0]) — 0..10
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
        public const short ActDiscardToCemetery = 10;
    }

    public sealed class EncodedDecisionV5
    {
        public short[] GlobalInts;       // [10]
        public float[] GlobalFloats;     // [96]
        public int PubLen;
        public int PubHotLen;
        public short[] PubInts;          // [PubLen * 8]
        public float[] PubFloats;        // [PubLen * 28]
        public int PrivLen;
        public short[] PrivInts;         // [PrivLen * 8]
        public float[] PrivFloats;       // [PrivLen * 28]
        public int ActLen;
        public short[] ActInts;          // [ActLen * 7]
        public float[] ActFloats;        // [ActLen * 16]
        public int HistoryRequested;
        public int HistoryEncoded;
    }

    public sealed class DecisionContextV5
    {
        public ClientGameData Data;
        public PublicStateTrackerV5 Tracker;
        public int SmallRound;
        public int TurnInRound;
        public int MulliganRemaining;
        public bool IsBlueCoin;
        public int BalancePoint;
        public Faction MyFaction;
        public Faction EnemyFaction;
        public float R1WinnerMe;
        public bool WentFirstThisRound;
        public int MySeat;
        public bool AllowVoluntaryDiscard;
        public IReadOnlyList<PublicTurnEvent> PublicHistory;
        public Func<(IList<GameCard> EnemyHand, IList<GameCard> EnemyDeck, IList<GameCard>[] EnemyPlace)> PrivilegedProvider;
    }

    public sealed class PublicStateTrackerV5
    {
        public const int MaxKnownDeckTop = 3;
        public const int MaxKnownDeckBottom = 2;

        private readonly Dictionary<int, CardStatus> _knownEnemyHand = new Dictionary<int, CardStatus>();
        private readonly List<string> _knownDeckTop = new List<string>(MaxKnownDeckTop);
        private readonly List<string> _knownDeckBottom = new List<string>(MaxKnownDeckBottom);
        private readonly HashSet<string> _mulliganBlacklist = new HashSet<string>(StringComparer.Ordinal);

        private int _nextTriggerInstanceId = 0;
        private string _pendingMenuChosenDeckCardId;
        private string _pendingMenuUnchosenDeckCardId;
        private bool _pendingMenuPlaysChosen;

        public IReadOnlyDictionary<int, CardStatus> KnownEnemyHand => _knownEnemyHand;
        public IReadOnlyList<string> KnownDeckTop => _knownDeckTop;
        public IReadOnlyList<string> KnownDeckBottom => _knownDeckBottom;
        public IReadOnlySet<string> MulliganBlacklist => _mulliganBlacklist;

        public bool InMulligan { get; private set; }
        public int ActiveTriggerInstanceId { get; private set; }
        public string ActiveTriggerCardId { get; private set; }
        public short ActiveModalOptId { get; private set; }
        public int ActiveSubStepIdx { get; private set; }

        public string EnemyLastPlayedCardId { get; private set; }
        public string EnemyPrevPlayedCardId { get; private set; }
        public string MyLeaderCardId { get; private set; }
        public string EnemyLeaderCardId { get; private set; }

        public int StartingAlchemyCount { get; private set; }
        public bool StartingAlchemyInitialized { get; private set; }
        public int MyBeastsPlayedCount { get; private set; }
        public int MyConsumeCount { get; private set; }
        public int EnemyShuffledToDeckCount { get; private set; }

        public int EnemyBanishedGolds { get; private set; }
        public int EnemyBanishedSilvers { get; private set; }
        public int EnemyBanishedCoppers { get; private set; }
        public int MyBanishedGolds { get; private set; }
        public int MyBanishedSilvers { get; private set; }
        public int MyBanishedCoppers { get; private set; }

        public PublicStateTrackerV5() { }

        public PublicStateTrackerV5 Clone()
        {
            var copy = new PublicStateTrackerV5
            {
                _nextTriggerInstanceId = _nextTriggerInstanceId,
                InMulligan = InMulligan,
                ActiveTriggerInstanceId = ActiveTriggerInstanceId,
                ActiveTriggerCardId = ActiveTriggerCardId,
                ActiveModalOptId = ActiveModalOptId,
                ActiveSubStepIdx = ActiveSubStepIdx,
                EnemyLastPlayedCardId = EnemyLastPlayedCardId,
                EnemyPrevPlayedCardId = EnemyPrevPlayedCardId,
                MyLeaderCardId = MyLeaderCardId,
                EnemyLeaderCardId = EnemyLeaderCardId,
                StartingAlchemyCount = StartingAlchemyCount,
                StartingAlchemyInitialized = StartingAlchemyInitialized,
                MyBeastsPlayedCount = MyBeastsPlayedCount,
                MyConsumeCount = MyConsumeCount,
                EnemyShuffledToDeckCount = EnemyShuffledToDeckCount,
                EnemyBanishedGolds = EnemyBanishedGolds,
                EnemyBanishedSilvers = EnemyBanishedSilvers,
                EnemyBanishedCoppers = EnemyBanishedCoppers,
                MyBanishedGolds = MyBanishedGolds,
                MyBanishedSilvers = MyBanishedSilvers,
                MyBanishedCoppers = MyBanishedCoppers,
            };
            foreach (var kv in _knownEnemyHand)
                copy._knownEnemyHand[kv.Key] = ClonePublicCard(kv.Value);
            copy._knownDeckTop.AddRange(_knownDeckTop);
            copy._knownDeckBottom.AddRange(_knownDeckBottom);
            foreach (var id in _mulliganBlacklist)
                copy._mulliganBlacklist.Add(id);
            return copy;
        }

        public void InitFromMyStartingDeck(string myLeaderCardId, IEnumerable<string> myStartingDeckCardIds)
        {
            if (!string.IsNullOrEmpty(myLeaderCardId))
                MyLeaderCardId = myLeaderCardId;
            if (myStartingDeckCardIds == null) return;
            int alch = 0;
            foreach (var cid in myStartingDeckCardIds)
            {
                if (!string.IsNullOrEmpty(cid) &&
                    GwentMap.CardMap.TryGetValue(cid, out var info) &&
                    info.Categories != null &&
                    info.Categories.Contains(Categorie.Alchemy))
                {
                    alch++;
                }
            }
            StartingAlchemyCount = alch;
            StartingAlchemyInitialized = true;
        }

        public void WipeKnownDeckOrder()
        {
            _knownDeckTop.Clear();
            _knownDeckBottom.Clear();
        }

        public void ResetTriggerScope()
        {
            ActiveTriggerInstanceId = 0;
            ActiveTriggerCardId = null;
            ActiveModalOptId = 0;
            ActiveSubStepIdx = 0;
            _pendingMenuChosenDeckCardId = null;
            _pendingMenuUnchosenDeckCardId = null;
            _pendingMenuPlaysChosen = false;
        }

        public void OnBeforePlayOrPassTurn(ClientGameData data)
        {
            ResetTriggerScope();
            SyncLeadersFromData(data);
        }

        public void OnPlayerChosePlayOrPass(ClientGameData data, RoundInfo chosen)
        {
            if (chosen == null || chosen.IsPass)
            {
                ResetTriggerScope();
                return;
            }
            ActiveModalOptId = 0;
            ActiveSubStepIdx = 0;
            ActiveTriggerInstanceId = ++_nextTriggerInstanceId;
            if (chosen.HandCardIndex == -1)
            {
                if (data?.MyLeader != null && data.MyLeader.Count > 0 && data.MyLeader[0] != null && !string.IsNullOrEmpty(data.MyLeader[0].CardId))
                    ActiveTriggerCardId = data.MyLeader[0].CardId;
                else
                    ActiveTriggerCardId = MyLeaderCardId;
            }
            else if (data?.MyHandCard != null && chosen.HandCardIndex >= 0 && chosen.HandCardIndex < data.MyHandCard.Count)
            {
                var c = data.MyHandCard[chosen.HandCardIndex];
                if (c != null && !string.IsNullOrEmpty(c.CardId))
                    ActiveTriggerCardId = c.CardId;
            }
        }

        public void OnPlayerChoseMenuOption(short modalOptId, MenuSelectCardInfo menuInfo = null, int chosenIdx = -1)
        {
            if (modalOptId > 0)
            {
                if (ActiveTriggerInstanceId == 0)
                    ActiveTriggerInstanceId = ++_nextTriggerInstanceId;
                ActiveModalOptId = modalOptId;
                ActiveSubStepIdx = 1;
            }
            _pendingMenuChosenDeckCardId = null;
            _pendingMenuUnchosenDeckCardId = null;
            _pendingMenuPlaysChosen = false;
            if (menuInfo?.SelectList != null && chosenIdx >= 0 && chosenIdx < menuInfo.SelectList.Count)
            {
                var chosen = menuInfo.SelectList[chosenIdx];
                if (chosen != null && !chosen.IsCardBack && !string.IsNullOrEmpty(chosen.CardId) &&
                    (chosen.CardRow == RowPosition.MyDeck || chosen.CardRow == RowPosition.None))
                {
                    _pendingMenuChosenDeckCardId = chosen.CardId;
                    _pendingMenuPlaysChosen = !string.IsNullOrEmpty(menuInfo.Title) && menuInfo.Title.Contains("打出", StringComparison.Ordinal);
                    if (menuInfo.SelectList.Count == 2)
                    {
                        var other = menuInfo.SelectList[1 - chosenIdx];
                        if (other != null && !other.IsCardBack && !string.IsNullOrEmpty(other.CardId))
                            _pendingMenuUnchosenDeckCardId = other.CardId;
                    }
                }
            }
        }

        public void OnSubDecisionStep()
        {
            if (ActiveTriggerInstanceId > 0)
                ActiveSubStepIdx = Math.Min(15, ActiveSubStepIdx + 1);
        }

        public void OnBeforeServerOperation(ClientGameData data, Operation<ServerOperationType> operation)
        {
            if (data == null || operation == null) return;
            var args = operation.Arguments.ToArray();
            switch (operation.OperationType)
            {
                case ServerOperationType.SetAllInfo:
                case ServerOperationType.SetCardsInfo:
                    if (args.Length > 0)
                    {
                        var gi = args[0].ToType<GameInfomation>();
                        if (gi != null)
                        {
                            if (gi.MyLeader != null && !string.IsNullOrEmpty(gi.MyLeader.CardId))
                                MyLeaderCardId = gi.MyLeader.CardId;
                            if (gi.EnemyLeader != null && !string.IsNullOrEmpty(gi.EnemyLeader.CardId))
                                EnemyLeaderCardId = gi.EnemyLeader.CardId;
                            if (gi.EnemyHandCard != null)
                            {
                                var list = gi.EnemyHandCard.ToList();
                                PruneKnownEnemyHandOutOfRange(list.Count);
                                for (int i = 0; i < list.Count; i++)
                                {
                                    var c = list[i];
                                    if (c != null && c.IsReveal && !c.IsCardBack && !string.IsNullOrEmpty(c.CardId))
                                        _knownEnemyHand[i] = ClonePublicCard(c);
                                }
                            }
                        }
                    }
                    break;

                case ServerOperationType.SetMyDeck:
                    if (!StartingAlchemyInitialized && args.Length > 0)
                    {
                        var deck = args[0].ToType<List<CardStatus>>();
                        if (deck != null)
                            TryInitAlchemyFromData(data.MyHandCard, deck);
                    }
                    break;

                case ServerOperationType.MulliganStart:
                    _mulliganBlacklist.Clear();
                    InMulligan = true;
                    break;

                case ServerOperationType.MulliganData:
                    if (args.Length >= 1)
                    {
                        int idx = args[0].ToType<int>();
                        if (data.MyHandCard != null && idx >= 0 && idx < data.MyHandCard.Count)
                        {
                            var oldCard = data.MyHandCard[idx];
                            if (oldCard != null && !string.IsNullOrEmpty(oldCard.CardId))
                                _mulliganBlacklist.Add(oldCard.CardId);
                        }
                    }
                    break;

                case ServerOperationType.MulliganEnd:
                    _mulliganBlacklist.Clear();
                    InMulligan = false;
                    WipeKnownDeckOrder();
                    break;

                case ServerOperationType.BigRoundShowPoint:
                    ResetTriggerScope();
                    break;

                case ServerOperationType.SetCard:
                    if (args.Length >= 2)
                    {
                        var loc = args[0].ToType<CardLocation>();
                        var card = args[1].ToType<CardStatus>();
                        if (loc != null && loc.RowPosition == RowPosition.EnemyHand)
                        {
                            if (card == null || card.IsCardBack || !card.IsReveal || string.IsNullOrEmpty(card.CardId))
                                _knownEnemyHand.Remove(loc.CardIndex);
                            else
                                _knownEnemyHand[loc.CardIndex] = ClonePublicCard(card);
                        }
                    }
                    break;

                case ServerOperationType.CreateCard:
                    if (args.Length >= 2)
                    {
                        var card = args[0].ToType<CardStatus>();
                        var loc = args[1].ToType<CardLocation>();
                        if (loc != null && loc.RowPosition == RowPosition.EnemyHand)
                        {
                            ShiftEnemyHandInsert(loc.CardIndex);
                            if (card != null && !card.IsCardBack && !card.Conceal && !string.IsNullOrEmpty(card.CardId))
                                _knownEnemyHand[loc.CardIndex] = ClonePublicCard(card);
                        }
                    }
                    break;

                case ServerOperationType.ShowCardBreakEffect:
                    if (args.Length >= 2)
                    {
                        var loc = args[0].ToType<CardLocation>();
                        var btype = args[1].ToType<CardBreakEffectType>();
                        if (btype == CardBreakEffectType.Consume && loc != null)
                        {
                            if (loc.RowPosition.IsMyRow() || data.IsMyTurn)
                                MyConsumeCount++;
                        }
                        else if (btype == CardBreakEffectType.Banish && loc != null)
                        {
                            RecordBanishFromLocation(data, loc, null);
                        }
                    }
                    break;

                case ServerOperationType.CardMove:
                    if (args.Length >= 1)
                    {
                        var info = args[0].ToType<MoveCardInfo>();
                        if (info != null)
                            HandleCardMove(data, info);
                    }
                    break;
            }
        }

        private void HandleCardMove(ClientGameData data, MoveCardInfo info)
        {
            var srcRp = info.Source.RowPosition;
            int srcIdx = info.Source.CardIndex;
            var dstRp = info.Target.RowPosition;
            int dstIdx = info.Target.CardIndex;

            CardStatus movedPublicCard = null;
            if (srcRp == RowPosition.EnemyHand && _knownEnemyHand.TryGetValue(srcIdx, out var tracked))
            {
                movedPublicCard = ClonePublicCard(tracked);
            }
            if (movedPublicCard == null && info.Card != null && !info.Card.IsCardBack && !info.Card.Conceal && !string.IsNullOrEmpty(info.Card.CardId))
            {
                movedPublicCard = ClonePublicCard(info.Card);
            }
            if (movedPublicCard == null && IsPubliclyInspectableZone(srcRp))
            {
                var srcCard = TryGetClientCard(data, srcRp, srcIdx);
                if (srcCard != null && !srcCard.IsCardBack && !srcCard.Conceal && !string.IsNullOrEmpty(srcCard.CardId))
                    movedPublicCard = ClonePublicCard(srcCard);
            }

            if (srcRp == RowPosition.EnemyHand)
            {
                ShiftEnemyHandRemove(srcIdx);
            }
            if (dstRp == RowPosition.EnemyHand)
            {
                int curCount = data.EnemyHandCard?.Count ?? 0;
                int maxIdx = srcRp == RowPosition.EnemyHand ? Math.Max(0, curCount - 1) : curCount;
                int insertIdx = Math.Clamp(dstIdx, 0, maxIdx);
                ShiftEnemyHandInsert(insertIdx);
                if (movedPublicCard != null && srcRp != RowPosition.EnemyDeck)
                {
                    bool nowRevealed = info.Card != null && !info.Card.IsCardBack && info.Card.IsReveal;
                    movedPublicCard.IsReveal = nowRevealed;
                    movedPublicCard.IsCardBack = false;
                    movedPublicCard.Conceal = false;
                    _knownEnemyHand[insertIdx] = movedPublicCard;
                }
            }

            if (srcRp == RowPosition.MyDeck && dstRp == RowPosition.MyDeck)
            {
                string deckMovedId = movedPublicCard?.CardId;
                if (string.IsNullOrEmpty(deckMovedId))
                {
                    deckMovedId = (_pendingMenuPlaysChosen && !string.IsNullOrEmpty(_pendingMenuUnchosenDeckCardId))
                        ? _pendingMenuUnchosenDeckCardId
                        : _pendingMenuChosenDeckCardId;
                    _pendingMenuChosenDeckCardId = null;
                    _pendingMenuUnchosenDeckCardId = null;
                }
                if (!string.IsNullOrEmpty(deckMovedId) && dstIdx == 0)
                {
                    RemoveDeckOrderCard(deckMovedId);
                    _knownDeckTop.Insert(0, deckMovedId);
                    if (_knownDeckTop.Count > MaxKnownDeckTop)
                        _knownDeckTop.RemoveAt(_knownDeckTop.Count - 1);
                }
                else if (!string.IsNullOrEmpty(deckMovedId) && dstIdx >= Math.Max(1, data.MyDeckCount - 1))
                {
                    RemoveDeckOrderCard(deckMovedId);
                    _knownDeckBottom.Insert(0, deckMovedId);
                    if (_knownDeckBottom.Count > MaxKnownDeckBottom)
                        _knownDeckBottom.RemoveAt(_knownDeckBottom.Count - 1);
                }
                else
                {
                    WipeKnownDeckOrder();
                }
            }
            else if (srcRp == RowPosition.MyDeck && dstRp != RowPosition.MyDeck)
            {
                if (movedPublicCard != null)
                {
                    if (_knownDeckTop.Count > 0 && string.Equals(_knownDeckTop[0], movedPublicCard.CardId, StringComparison.Ordinal))
                        _knownDeckTop.RemoveAt(0);
                    else
                        RemoveDeckOrderCard(movedPublicCard.CardId);
                }
                else if ((dstRp == RowPosition.MyStay || dstRp == RowPosition.MyHand) && _knownDeckTop.Count > 0)
                {
                    _knownDeckTop.RemoveAt(0);
                }
            }
            else if (srcRp != RowPosition.MyDeck && dstRp == RowPosition.MyDeck)
            {
                WipeKnownDeckOrder();
            }

            if (dstRp == RowPosition.EnemyDeck && srcRp != RowPosition.EnemyDeck && !srcRp.IsNone())
            {
                EnemyShuffledToDeckCount++;
            }

            if ((srcRp == RowPosition.MyHand || srcRp == RowPosition.MyLeader || srcRp == RowPosition.MyStay) &&
                (dstRp == RowPosition.MyRow1 || dstRp == RowPosition.MyRow2 || dstRp == RowPosition.MyRow3) &&
                movedPublicCard != null &&
                GwentMap.CardMap.TryGetValue(movedPublicCard.CardId, out var beastInfo) &&
                beastInfo.CardUseInfo == CardUseInfo.MyRow &&
                beastInfo.Categories != null && beastInfo.Categories.Contains(Categorie.Beast))
            {
                MyBeastsPlayedCount++;
            }

            if (dstRp == RowPosition.MyStay && srcRp != RowPosition.MyStay)
            {
                ActiveModalOptId = 0;
                ActiveSubStepIdx = 0;
                ActiveTriggerInstanceId = ++_nextTriggerInstanceId;
                if (movedPublicCard != null)
                    ActiveTriggerCardId = movedPublicCard.CardId;
            }
            else
            {
                bool stayActive = data.MyStay != null && data.MyStay.Count > 0;
                bool fromMyDeckOrCemSummon = (srcRp == RowPosition.MyDeck || srcRp == RowPosition.MyCemetery) && dstRp.IsOnPlace();
                bool fromMyTrigger = srcRp == RowPosition.MyHand || srcRp == RowPosition.MyLeader || srcRp == RowPosition.MyStay ||
                    ((srcRp == RowPosition.MyDeck || srcRp == RowPosition.MyCemetery) &&
                     ((dstRp.IsOnPlace() && !(fromMyDeckOrCemSummon && stayActive)) || dstRp == RowPosition.MyStay || dstRp == RowPosition.SpecialPlace));
                if (fromMyTrigger && movedPublicCard != null)
                {
                    if (srcRp == RowPosition.MyHand || srcRp == RowPosition.MyLeader)
                        ActiveTriggerInstanceId = ++_nextTriggerInstanceId;
                    ActiveTriggerCardId = movedPublicCard.CardId;
                }
            }

            bool fromEnemyOrigin = srcRp == RowPosition.EnemyHand || srcRp == RowPosition.EnemyLeader || srcRp == RowPosition.EnemyStay;
            if (fromEnemyOrigin && movedPublicCard != null)
            {
                if (!string.Equals(EnemyLastPlayedCardId, movedPublicCard.CardId, StringComparison.Ordinal) ||
                    srcRp == RowPosition.EnemyHand || srcRp == RowPosition.EnemyLeader)
                {
                    EnemyPrevPlayedCardId = EnemyLastPlayedCardId;
                    EnemyLastPlayedCardId = movedPublicCard.CardId;
                }
            }

            if (dstRp == RowPosition.Banish)
            {
                RecordBanishFromLocation(data, info.Source, movedPublicCard);
            }
        }

        private void RecordBanishFromLocation(ClientGameData data, CardLocation loc, CardStatus fallbackCard)
        {
            var rp = loc.RowPosition;
            bool isEnemySrc = rp == RowPosition.EnemyRow1 || rp == RowPosition.EnemyRow2 || rp == RowPosition.EnemyRow3 ||
                              rp == RowPosition.EnemyCemetery || rp == RowPosition.EnemyStay || rp == RowPosition.EnemyHand;
            bool isMySrc = rp == RowPosition.MyRow1 || rp == RowPosition.MyRow2 || rp == RowPosition.MyRow3 ||
                           rp == RowPosition.MyCemetery || rp == RowPosition.MyStay || rp == RowPosition.MyHand;
            if (!isEnemySrc && !isMySrc) return;

            CardStatus c = fallbackCard ?? TryGetClientCard(data, rp, loc.CardIndex);
            if (c == null || c.Conceal || c.IsCardBack || string.IsNullOrEmpty(c.CardId)) return;
            if (c.CardId == CardId.LandOfAThousandFables) return;
            if (GwentMap.CardMap.TryGetValue(c.CardId, out var gi) && gi.IsDerive) return;

            if (isEnemySrc)
            {
                if (c.Group == Group.Gold) EnemyBanishedGolds++;
                else if (c.Group == Group.Silver) EnemyBanishedSilvers++;
                else if (c.Group == Group.Copper) EnemyBanishedCoppers++;
            }
            else
            {
                if (c.Group == Group.Gold) MyBanishedGolds++;
                else if (c.Group == Group.Silver) MyBanishedSilvers++;
                else if (c.Group == Group.Copper) MyBanishedCoppers++;
            }
        }

        public void SyncLeadersFromData(ClientGameData data)
        {
            if (data == null) return;
            if (data.MyLeader != null && data.MyLeader.Count > 0 && data.MyLeader[0] != null && !string.IsNullOrEmpty(data.MyLeader[0].CardId))
                MyLeaderCardId = data.MyLeader[0].CardId;
            if (data.EnemyLeader != null && data.EnemyLeader.Count > 0 && data.EnemyLeader[0] != null && !string.IsNullOrEmpty(data.EnemyLeader[0].CardId))
                EnemyLeaderCardId = data.EnemyLeader[0].CardId;
        }

        private void TryInitAlchemyFromData(IList<CardStatus> hand, IList<CardStatus> deck)
        {
            int alch = 0;
            void Scan(IList<CardStatus> list)
            {
                if (list == null) return;
                for (int i = 0; i < list.Count; i++)
                {
                    var c = list[i];
                    if (c != null && !string.IsNullOrEmpty(c.CardId) &&
                        GwentMap.CardMap.TryGetValue(c.CardId, out var gi) &&
                        gi.Categories != null && gi.Categories.Contains(Categorie.Alchemy))
                    {
                        alch++;
                    }
                }
            }
            Scan(hand);
            Scan(deck);
            StartingAlchemyCount = alch;
            StartingAlchemyInitialized = true;
        }

        private void ShiftEnemyHandRemove(int removedIdx)
        {
            if (_knownEnemyHand.Count == 0) return;
            var updated = new Dictionary<int, CardStatus>(_knownEnemyHand.Count);
            foreach (var kv in _knownEnemyHand)
            {
                if (kv.Key == removedIdx) continue;
                updated[kv.Key > removedIdx ? kv.Key - 1 : kv.Key] = kv.Value;
            }
            _knownEnemyHand.Clear();
            foreach (var kv in updated) _knownEnemyHand[kv.Key] = kv.Value;
        }

        private void ShiftEnemyHandInsert(int insertIdx)
        {
            if (_knownEnemyHand.Count == 0) return;
            var updated = new Dictionary<int, CardStatus>(_knownEnemyHand.Count);
            foreach (var kv in _knownEnemyHand)
            {
                updated[kv.Key >= insertIdx ? kv.Key + 1 : kv.Key] = kv.Value;
            }
            _knownEnemyHand.Clear();
            foreach (var kv in updated) _knownEnemyHand[kv.Key] = kv.Value;
        }

        private void PruneKnownEnemyHandOutOfRange(int handCount)
        {
            if (_knownEnemyHand.Count == 0) return;
            var toRemove = new List<int>();
            foreach (var k in _knownEnemyHand.Keys)
                if (k < 0 || k >= handCount) toRemove.Add(k);
            for (int i = 0; i < toRemove.Count; i++)
                _knownEnemyHand.Remove(toRemove[i]);
        }

        private void RemoveDeckOrderCard(string cardId)
        {
            for (int i = 0; i < _knownDeckTop.Count; i++)
            {
                if (string.Equals(_knownDeckTop[i], cardId, StringComparison.Ordinal))
                {
                    _knownDeckTop.RemoveAt(i);
                    return;
                }
            }
            for (int i = 0; i < _knownDeckBottom.Count; i++)
            {
                if (string.Equals(_knownDeckBottom[i], cardId, StringComparison.Ordinal))
                {
                    _knownDeckBottom.RemoveAt(i);
                    return;
                }
            }
        }

        private static bool IsPubliclyInspectableZone(RowPosition rp) =>
            rp == RowPosition.EnemyRow1 || rp == RowPosition.EnemyRow2 || rp == RowPosition.EnemyRow3 ||
            rp == RowPosition.MyRow1 || rp == RowPosition.MyRow2 || rp == RowPosition.MyRow3 ||
            rp == RowPosition.EnemyStay || rp == RowPosition.MyStay ||
            rp == RowPosition.EnemyCemetery || rp == RowPosition.MyCemetery ||
            rp == RowPosition.MyHand || rp == RowPosition.MyLeader || rp == RowPosition.EnemyLeader;

        private static CardStatus TryGetClientCard(ClientGameData data, RowPosition rp, int idx)
        {
            if (data == null || idx < 0) return null;
            IList<CardStatus> list = rp switch
            {
                RowPosition.MyCemetery => data.MyCemetery,
                RowPosition.EnemyCemetery => data.EnemyCemetery,
                _ => rp.IsOnRow() ? data.GetRow(rp) : null,
            };
            if (list == null || idx >= list.Count) return null;
            return list[idx];
        }

        private static CardStatus ClonePublicCard(CardStatus s)
        {
            if (s == null || s.IsCardBack || s.Conceal || string.IsNullOrEmpty(s.CardId) || !GwentMap.CardMap.ContainsKey(s.CardId))
                return null;
            var c = new CardStatus(s.CardId) { CardRow = s.CardRow };
            c.CopyCurrentStateFrom(s);
            c.Conceal = false;
            c.IsCardBack = false;
            return c;
        }
    }

    public sealed class VocabV5
    {
        private static readonly Lazy<VocabV5> _instance = new Lazy<VocabV5>(() => LoadDefault());
        public static VocabV5 Instance => _instance.Value;

        private readonly Dictionary<string, short> _exactTitleToId = new Dictionary<string, short>(StringComparer.Ordinal);
        private readonly List<(short Id, string[] Substrings)> _semanticBuckets = new List<(short Id, string[] Substrings)>();
        private readonly Dictionary<string, short> _modalKeyToId = new Dictionary<string, short>(StringComparer.Ordinal);
        private readonly Dictionary<string, short> _modalCardInfoToId = new Dictionary<string, short>(StringComparer.Ordinal);
        private readonly Dictionary<string, short> _modalNameInfoToId = new Dictionary<string, short>(StringComparer.Ordinal);
        private readonly Dictionary<string, short> _modalInfoToId = new Dictionary<string, short>(StringComparer.Ordinal);

        public int TitleVocabSize { get; private set; }
        public int ModalVocabSize { get; private set; }
        public int TitleCollisions { get; private set; }
        public int ModalCollisions { get; private set; }
        public bool LoadedTitleJson { get; private set; }
        public bool LoadedModalJson { get; private set; }
        public string TitleJsonPath { get; private set; }
        public string ModalJsonPath { get; private set; }

        private VocabV5() { }

        public static VocabV5 LoadDefault()
        {
            string titlePath = FindDataFile("menu_title_vocab_v5.json");
            string modalPath = FindDataFile("modal_option_vocab_v5.json");
            return LoadFromPaths(titlePath, modalPath);
        }

        public static VocabV5 LoadFromPaths(string titlePath, string modalPath)
        {
            var v = new VocabV5();
            if (!string.IsNullOrEmpty(titlePath) && File.Exists(titlePath))
                v.LoadTitleJson(titlePath);
            else
                v.LoadFallbackTitles();

            if (!string.IsNullOrEmpty(modalPath) && File.Exists(modalPath))
                v.LoadModalJson(modalPath);
            else
                v.LoadFallbackModals();

            return v;
        }

        public short ClassifyMenuTitle(string title)
        {
            if (string.IsNullOrEmpty(title)) return 0;
            if (_exactTitleToId.TryGetValue(title, out short exactId))
                return exactId;
            for (int i = 0; i < _semanticBuckets.Count; i++)
            {
                var (id, subs) = _semanticBuckets[i];
                for (int j = 0; j < subs.Length; j++)
                {
                    if (title.Contains(subs[j], StringComparison.Ordinal))
                        return id;
                }
            }
            return 0;
        }

        public short GetModalOptionId(CardStatus card)
        {
            if (card == null || card.IsCardBack || string.IsNullOrEmpty(card.Info))
                return 0;
            string cid = card.CardId ?? string.Empty;
            string name = card.Name ?? string.Empty;
            string info = card.Info;

            if (_modalKeyToId.TryGetValue($"{cid}|{name}|{info}", out short id)) return id;
            if (_modalCardInfoToId.TryGetValue($"{cid}|{info}", out id)) return id;
            if (_modalNameInfoToId.TryGetValue($"{name}|{info}", out id)) return id;
            if (_modalInfoToId.TryGetValue(info, out id)) return id;
            return 0;
        }

        private void LoadTitleJson(string path)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var root = doc.RootElement;
            TitleVocabSize = root.TryGetProperty("vocab_size", out var vs) ? vs.GetInt32() : 0;
            TitleCollisions = root.TryGetProperty("collisions", out var col) ? col.GetInt32() : 0;

            if (root.TryGetProperty("exact_title_to_id", out var exact))
            {
                foreach (var prop in exact.EnumerateObject())
                {
                    short id = (short)prop.Value.GetInt32();
                    if (_exactTitleToId.ContainsKey(prop.Name)) TitleCollisions++;
                    _exactTitleToId[prop.Name] = id;
                }
            }
            if (root.TryGetProperty("semantic_buckets", out var buckets))
            {
                foreach (var b in buckets.EnumerateArray())
                {
                    short id = (short)b.GetProperty("id").GetInt32();
                    var subs = new List<string>();
                    foreach (var s in b.GetProperty("substrings").EnumerateArray())
                    {
                        var str = s.GetString();
                        if (!string.IsNullOrEmpty(str)) subs.Add(str);
                    }
                    _semanticBuckets.Add((id, subs.ToArray()));
                }
                _semanticBuckets.Sort((a, b) => a.Id.CompareTo(b.Id));
            }
            LoadedTitleJson = true;
            TitleJsonPath = path;
        }

        private void LoadModalJson(string path)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var root = doc.RootElement;
            ModalVocabSize = root.TryGetProperty("vocab_size", out var vs) ? vs.GetInt32() : 0;
            ModalCollisions = root.TryGetProperty("collisions", out var col) ? col.GetInt32() : 0;

            ReadDict(root, "key_to_id", _modalKeyToId);
            ReadDict(root, "card_info_to_id", _modalCardInfoToId);
            ReadDict(root, "name_info_to_id", _modalNameInfoToId);
            ReadDict(root, "info_to_id", _modalInfoToId);

            LoadedModalJson = true;
            ModalJsonPath = path;
        }

        private static void ReadDict(JsonElement root, string propName, Dictionary<string, short> dst)
        {
            if (!root.TryGetProperty(propName, out var obj)) return;
            foreach (var prop in obj.EnumerateObject())
                dst[prop.Name] = (short)prop.Value.GetInt32();
        }

        private void LoadFallbackTitles()
        {
            (string Title, short Id)[] exact =
            {
                ("请选择你认为后手价值的点数", 1),
                ("选则放回三张牌", 12), ("选择1张卡牌", 13), ("选择一个选项", 14), ("选择一张卡牌", 15),
                ("选择一张牌", 16), ("选择一张牌返回牌组", 17), ("选择三张卡牌", 18), ("选择丢弃一张牌", 19),
                ("选择丢弃三张牌", 20), ("选择两个选项", 21), ("选择交换张牌", 22), ("选择任意张牌", 23),
                ("选择品质", 24), ("选择增益1张单位牌", 25), ("选择增益1张牌", 26), ("选择增益一张牌", 27),
                ("选择复活一张牌", 28), ("选择强化两张牌", 29), ("选择打出一张牌", 30), ("选择抽一张牌", 31),
                ("选择最多8个友军猎魔人或精灵移至此排", 32), ("选择最多8个复活目标", 33), ("选择生成一张卡", 34),
            };
            foreach (var (t, id) in exact) _exactTitleToId[t] = id;
            _semanticBuckets.Add((1, new[] { "后手价值" }));
            _semanticBuckets.Add((2, new[] { "生成" }));
            _semanticBuckets.Add((3, new[] { "打出" }));
            _semanticBuckets.Add((4, new[] { "复活" }));
            _semanticBuckets.Add((5, new[] { "揭示" }));
            _semanticBuckets.Add((6, new[] { "抽取", "抽" }));
            _semanticBuckets.Add((7, new[] { "放回", "返回牌组" }));
            _semanticBuckets.Add((8, new[] { "丢弃", "弃" }));
            _semanticBuckets.Add((9, new[] { "交换", "调度" }));
            _semanticBuckets.Add((10, new[] { "吞噬" }));
            _semanticBuckets.Add((11, new[] { "摧毁", "放逐" }));
            TitleVocabSize = 35;
            TitleCollisions = 0;
        }

        private void LoadFallbackModals()
        {
            (string Cid, string Name, string Info, short Id)[] items =
            {
                ("12020", "猜疑", "GaunterODimm_1_LowerThanSix", 1),
                ("12020", "警告", "GaunterODimm_2_EqualToSix", 2),
                ("12020", "贪婪", "GaunterODimm_3_HigherThanSix", 3),
                ("12027", "超然之力", "Aguara_1_BoostLowest", 4),
                ("12027", "狂热攻势", "Aguara_2_DamageHighest", 5),
                ("12027", "幻象", "Aguara_3_BoostHand", 6),
                ("12027", "诱拐", "Aguara_4_CharmElf", 7),
                ("12042", "均衡", "Sihil_1_DamageOdd", 8),
                ("12042", "分裂", "Sihil_2_DamageEven", 9),
                ("12042", "装备", "Sihil_3_PlayUnit", 10),
                ("13023", "挑拨", "BlackBlood_1_CreateVampire", 11),
                ("13023", "剧毒", "BlackBlood_2_DestroyVampire", 12),
                ("13040", "曼德拉甘酒", "Mandrake_1_Strenghten", 13),
                ("13040", "曼德拉根茎提取物", "Mandrake_2_Weaken", 14),
                ("14013", "突变诱发物", "Mardroeme_1_Strenghten", 15),
                ("14013", "毒物", "Mardroeme_2_Weaken", 16),
                ("15001", "", "ShupeKnight_1_Strengthen", 17),
                ("15001", "", "ShupeKnight_2_Resilience", 18),
                ("15001", "", "ShupeKnight_3_Duel", 19),
                ("15001", "", "ShupeKnight_4_Reset", 20),
                ("15001", "", "ShupeKnight_5_Destroy", 21),
                ("15002", "", "ShupeHunter_1_SingleDamage", 22),
                ("15002", "", "ShupeHunter_2_RepeatedDamage", 23),
                ("15002", "", "ShupeHunter_3_Replay", 24),
                ("15002", "", "ShupeHunter_4_PlayFromDeck", 25),
                ("15002", "", "ShupeHunter_5_ClearSky", 26),
                ("15003", "", "ShupeMage_1_DrawCard", 27),
                ("15003", "", "ShupeMage_2_Charm", 28),
                ("15003", "", "ShupeMage_3_Hazard", 29),
                ("15003", "", "ShupeMage_4_Damage", 30),
                ("15003", "", "ShupeMage_5_Special", 31),
                ("22012", "罪恶之力", "WeavessIncantation_1_Strenghten", 32),
                ("22012", "邪物召唤", "WeavessIncantation_2_PlayRelict", 33),
                ("32011", "屠宰", "LethoKingslayer_1_Destroy", 34),
                ("32011", "诡计", "LethoKingslayer_2_PlayTactic", 35),
                ("33021", "毒药", "Cadaverine_1_DamegeCategory", 36),
                ("33021", "强酸", "Cadaverine_2_DestroyNeutral", 37),
                ("42007", "", "RocheMerciless_1_PlayTemeria", 38),
                ("42007", "", "RocheMerciless_2_DestroyAmbush", 39),
                ("42010", "禁术", "Kiyan_1_CreateAlchemy", 40),
                ("42010", "忌器", "Kiyan_2_PlayItem", 41),
                ("44033", "", "Winch_1_Resurect", 42),
                ("44033", "", "Winch_2_Boost", 43),
                ("52013", "暴行", "IsengrimOutlaw_1_PlaySpecial", 44),
                ("52013", "后援", "IsengrimOutlaw_2_CreateElf", 45),
                ("53021", "警告", "MahakamHorn_1_CreateDwarf", 46),
                ("53021", "战斗的召唤", "MahakamHorn_2_Strenghten", 47),
                ("62012", "寄生之缚", "Hym_1_PlayCursed", 48),
                ("62012", "低语", "Hym_2_PlaySilver", 49),
                ("64034", "野兽", "BoneTalisman_1_ResurectBeast", 50),
                ("64034", "再生", "BoneTalisman_2_Strenghten", 51),
                ("70003", "", "Hammond_1_SpawnMachine", 52),
                ("70003", "", "Hammond_2_BoostMachines", 53),
                ("70086", "", "PhilippaLodgeMistress_1_PlayMage", 54),
                ("70086", "", "PhilippaLodgeMistress_2_CreateSpell", 55),
                ("70102", "", "DetlaffCrimsonCurse_1_Boon", 56),
                ("70102", "", "DetlaffCrimsonCurse_2_Hazard", 57),
                ("70137", "", "TheGreatOak_1_Weaken", 58),
                ("70137", "", "TheGreatOak_2_Resurrect", 59),
                ("70193", "变为铜色", "Masquerade_ChangeCopper", 60),
                ("70193", "变为金色", "Masquerade_ChangeGold", 61),
                ("70193", "变为银色", "Masquerade_ChangeSilver", 62),
                ("70203", "", "AxelThreeEyes_1_SpawnCrows", 63),
                ("70203", "", "AxelThreeEyes_2_CreateCrowEyes", 64),
            };
            foreach (var (cid, name, info, id) in items)
            {
                _modalKeyToId[$"{cid}|{name}|{info}"] = id;
                _modalCardInfoToId[$"{cid}|{info}"] = id;
                _modalNameInfoToId[$"{name}|{info}"] = id;
                _modalInfoToId[info] = id;
            }
            ModalVocabSize = 65;
            ModalCollisions = 0;
        }

        private static string FindDataFile(string fileName)
        {
            string[] bases = { Directory.GetCurrentDirectory(), AppContext.BaseDirectory };
            foreach (var start in bases)
            {
                if (string.IsNullOrEmpty(start)) continue;
                var dir = new DirectoryInfo(start);
                for (int depth = 0; depth < 8 && dir != null; depth++, dir = dir.Parent)
                {
                    var cand = Path.Combine(dir.FullName, "data", fileName);
                    if (File.Exists(cand)) return cand;
                }
            }
            return null;
        }
    }

    public static class NeuralEncoderV5
    {
        private static readonly RowPosition[] MyRows = { RowPosition.MyRow1, RowPosition.MyRow2, RowPosition.MyRow3 };
        private static readonly RowPosition[] EnemyRows = { RowPosition.EnemyRow1, RowPosition.EnemyRow2, RowPosition.EnemyRow3 };

        public static (EncodedDecisionV5 Enc, List<RoundInfo> Actions) EncodePlayOrPass(DecisionContextV5 ctx, bool forbidPass = false)
        {
            var data = ctx.Data;
            int histReserve = ComputeHistoryReserve(ctx);
            var builder = new TokenBuilderV5(FeatureSpecV5.MaxPubTokens);
            AddStandardZones(builder, data, null, null, null, ctx, isMulligan: false, histReserve: histReserve);

            var actions = new List<RoundInfo>(64);
            var actInts = new List<short>(64 * FeatureSpecV5.ActIntDim);
            var actFloats = new List<float>(64 * FeatureSpecV5.ActFloatDim);
            var groupCounts = new Dictionary<int, int>(32);
            var actionGroups = new List<int>(64);

            var playableIndices = new List<(int HandIndex, CardStatus Card, RowPosition SrcRow, int SrcIdx)>();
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

            var uniquePlayables = new List<(int HandIndex, CardStatus Card, RowPosition SrcRow, int SrcIdx, string GKey)>(playableIndices.Count);
            var seenActionKeys = new HashSet<string>(playableIndices.Count, StringComparer.Ordinal);
            foreach (var item in playableIndices)
            {
                var card = item.Card;
                if (!GwentMap.CardMap.ContainsKey(card.CardId)) continue;
                string gKey = item.HandIndex == -1
                    ? "LEADER"
                    : $"{card.CardId}|{card.Strength}|{card.HealthStatus}|{card.Armor}|{(card.IsShield ? 1 : 0)}|{(card.IsReveal ? 1 : 0)}|{(card.IsDoomed ? 1 : 0)}|{(card.IsResilience ? 1 : 0)}|{card.EffectCounter}|{(card.EffectUsedFlag ? 1 : 0)}";
                if (seenActionKeys.Add(gKey))
                    uniquePlayables.Add((item.HandIndex, card, item.SrcRow, item.SrcIdx, gKey));
            }

            int passCount = (!forbidPass || playableIndices.Count == 0) ? 1 : 0;
            if (passCount > 0)
            {
                actions.Add(new RoundInfo { IsPass = true });
                actionGroups.Add(0);
                groupCounts[0] = 1;
                AddActionRaw(actInts, actFloats, FeatureSpecV5.ActPass, -1, -1, -1, -1, 0, 0,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1f, 0f, 0f);
            }

            var keyToGroup = new Dictionary<string, short>(32, StringComparer.Ordinal);
            short nextGroup = 1;
            var forcedDiscardHandIdx = new HashSet<int>();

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

                float rarityScore = GetRarityScore(card.Group);
                float cardPow = card.Strength + card.HealthStatus;

                if (useInfo == CardUseInfo.AnyPlace || useInfo == CardUseInfo.MyPlace || useInfo == CardUseInfo.EnemyPlace)
                {
                    if (actions.Count >= FeatureSpecV5.MaxActions) break;
                    actions.Add(new RoundInfo
                    {
                        IsPass = false,
                        HandCardIndex = handIdx,
                        CardLocation = new CardLocation { RowPosition = RowPosition.SpecialPlace, CardIndex = 0 },
                    });
                    actionGroups.Add(grpId);
                    groupCounts[grpId] = groupCounts.GetValueOrDefault(grpId, 0) + 1;
                    AddActionRaw(actInts, actFloats, FeatureSpecV5.ActPlaySpecial, primaryTok, -1, -1, -1, grpId, 0,
                        0, 0, 0, 0, 0, 0, 0, 0, useInfo == CardUseInfo.EnemyPlace ? 1f : 0f,
                        cardPow / 30f, 0, 0, 0, 0f, 0f, rarityScore);
                }
                else
                {
                    var placements = EnumerateAllPlacements(data, useInfo);
                    if (placements.Count == 0)
                    {
                        if (actions.Count < FeatureSpecV5.MaxActions)
                        {
                            forcedDiscardHandIdx.Add(handIdx);
                            actions.Add(new RoundInfo
                            {
                                IsPass = false,
                                HandCardIndex = handIdx,
                                CardLocation = new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 },
                            });
                            actionGroups.Add(grpId);
                            groupCounts[grpId] = groupCounts.GetValueOrDefault(grpId, 0) + 1;
                            AddActionRaw(actInts, actFloats, FeatureSpecV5.ActDiscardToCemetery, primaryTok, -1, -1, -1, grpId, 0,
                                0, 1f, 0, 0, 0, 0, 0, 0, 0, cardPow / 30f, 0, 0, 0, 0f, 0f, rarityScore);
                        }
                    }
                    else
                    {
                        foreach (var loc in placements)
                        {
                            if (actions.Count >= FeatureSpecV5.MaxActions) break;
                            actions.Add(new RoundInfo
                            {
                                IsPass = false,
                                HandCardIndex = handIdx,
                                CardLocation = loc,
                            });
                            actionGroups.Add(grpId);
                            groupCounts[grpId] = groupCounts.GetValueOrDefault(grpId, 0) + 1;
                            AddPlacementAction(builder, data, actInts, actFloats,
                                FeatureSpecV5.ActPlayToRow, primaryTok, loc, grpId, cardPow, rarityScore);
                        }
                    }
                }
            }

            if (ctx.AllowVoluntaryDiscard)
            {
                foreach (var (handIdx, card, srcRow, srcIdx, _) in uniquePlayables)
                {
                    if (handIdx < 0) continue;
                    if (forcedDiscardHandIdx.Contains(handIdx)) continue;
                    if (actions.Count >= FeatureSpecV5.MaxActions) break;

                    int primaryTok = builder.GetTokenIndex(srcRow, srcIdx);
                    short discGrpId = nextGroup++;
                    float rarityScore = GetRarityScore(card.Group);
                    float cardPow = card.Strength + card.HealthStatus;

                    actions.Add(new RoundInfo
                    {
                        IsPass = false,
                        HandCardIndex = handIdx,
                        CardLocation = new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 },
                    });
                    actionGroups.Add(discGrpId);
                    groupCounts[discGrpId] = 1;
                    AddActionRaw(actInts, actFloats, FeatureSpecV5.ActDiscardToCemetery, primaryTok, -1, -1, -1, discGrpId, 1,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, cardPow / 30f, 0, 0, 0, 1f, 0f, rarityScore);
                }
            }

            for (int a = 0; a < actions.Count; a++)
            {
                int cnt = Math.Max(1, groupCounts[actionGroups[a]]);
                int fBase = a * FeatureSpecV5.ActFloatDim;
                actFloats[fBase + 13] = cnt == 1 ? 1f : 0f;
                actFloats[fBase + 14] = MathF.Log(cnt);
            }

            var enc = FinalizeDecision(ctx, builder, FeatureSpecV5.DecPlayOrPass, 0, 0, 1, false, 0, false,
                actions.Count, actInts, actFloats, histReserve);
            return (enc, actions);
        }

        public static (EncodedDecisionV5 Enc, List<int> Actions) EncodeMulligan(DecisionContextV5 ctx)
        {
            var data = ctx.Data;
            int histReserve = ComputeHistoryReserve(ctx);
            var builder = new TokenBuilderV5(FeatureSpecV5.MaxPubTokens);
            AddStandardZones(builder, data, null, null, null, ctx, isMulligan: true, histReserve: histReserve);

            var actions = new List<int>(16);
            var actInts = new List<short>(16 * FeatureSpecV5.ActIntDim);
            var actFloats = new List<float>(16 * FeatureSpecV5.ActFloatDim);

            actions.Add(-1);
            AddActionRaw(actInts, actFloats, FeatureSpecV5.ActMulliganStop, -1, -1, -1, -1, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1f, 0f, 0f);

            for (int i = 0; i < data.MyHandCard.Count && actions.Count < FeatureSpecV5.MaxActions; i++)
            {
                var c = data.MyHandCard[i];
                if (c == null) continue;
                int tokIdx = builder.GetTokenIndex(RowPosition.MyHand, i);
                short grpId = (short)actions.Count;
                float rarityScore = GetRarityScore(c.Group);
                actions.Add(i);
                AddActionRaw(actInts, actFloats, FeatureSpecV5.ActMulliganSwap, tokIdx, -1, -1, -1, grpId, 0,
                    0, 0, 0, 0, (i + 0.5f) / Math.Max(1, data.MyHandCard.Count), 0, 0, 0, 0,
                    (c.Strength + c.HealthStatus) / 30f, 0, 0, 0, 1f, 0f, rarityScore);
            }

            var enc = FinalizeDecision(ctx, builder, FeatureSpecV5.DecMulligan, 0, 9,
                ctx.MulliganRemaining, true, 0, false, actions.Count, actInts, actFloats, histReserve);
            return (enc, actions);
        }

        public static (EncodedDecisionV5 Enc, List<CardLocation> Actions) EncodeSelectPlace(
            DecisionContextV5 ctx,
            PlaceSelectCardsInfo info,
            IReadOnlyList<CardLocation> remainingLegal,
            HashSet<(RowPosition, int)> alreadySelected)
        {
            var data = ctx.Data;
            int histReserve = ComputeHistoryReserve(ctx);
            var selectableSet = new HashSet<(RowPosition, int)>();
            foreach (var loc in remainingLegal) selectableSet.Add((loc.RowPosition, loc.CardIndex));

            var builder = new TokenBuilderV5(FeatureSpecV5.MaxPubTokens);
            AddStandardZones(builder, data, selectableSet, alreadySelected, info.SelectCard, ctx, isMulligan: false, histReserve: histReserve);

            var triggerCard = SafeGetCard(data, info.SelectCard);
            string trigCardId = (triggerCard != null && !string.IsNullOrEmpty(triggerCard.CardId))
                ? triggerCard.CardId
                : ctx.Tracker?.ActiveTriggerCardId;
            short triggerCardIdx = ResolveCardIdxAt(data, info.SelectCard);
            if (triggerCardIdx <= 1 && !string.IsNullOrEmpty(trigCardId))
                triggerCardIdx = CardVocabV5.Instance.GetIndex(trigCardId);

            var actions = new List<CardLocation>(remainingLegal.Count);
            var actInts = new List<short>(remainingLegal.Count * FeatureSpecV5.ActIntDim);
            var actFloats = new List<float>(remainingLegal.Count * FeatureSpecV5.ActFloatDim);

            foreach (var loc in remainingLegal)
            {
                if (actions.Count >= FeatureSpecV5.MaxActions) break;
                int tokIdx = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex);
                int rowTokIdx = builder.GetRowStatusTokenIndex(loc.RowPosition);
                GetRowStats(data, loc.RowPosition, out float rowPts, out int rowCnt, out float rowHaz, out float rowEntryTrap, out float rowMax);

                int leftTok = -1, rightTok = -1;
                float leftCrew = 0f, rightCrew = 0f;
                if (loc.RowPosition.IsOnPlace())
                {
                    var rowList = data.GetRow(loc.RowPosition);
                    if (rowList != null)
                    {
                        if (loc.CardIndex - 1 >= 0 && loc.CardIndex - 1 < rowList.Count)
                        {
                            leftTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex - 1);
                            var lc = rowList[loc.CardIndex - 1];
                            leftCrew = (lc != null && !lc.Conceal && !lc.IsCardBack) ? lc.CrewCount : 0f;
                        }
                        if (loc.CardIndex + 1 < rowList.Count)
                        {
                            rightTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex + 1);
                            var rc = rowList[loc.CardIndex + 1];
                            rightCrew = (rc != null && !rc.Conceal && !rc.IsCardBack) ? rc.CrewCount : 0f;
                        }
                    }
                }

                var targetCard = SafeGetCard(data, loc);
                bool visible = targetCard != null && !targetCard.Conceal && !targetCard.IsCardBack;
                bool isEnemy = IsEnemyZone(loc.RowPosition);
                int curPowInt = visible ? (targetCard.Strength + targetCard.HealthStatus) : 0;
                float curPow = curPowInt;
                float effHpWithArmor = visible ? (curPow + Math.Max(0, targetCard.Armor)) : 0f;
                float hpStat = visible ? Math.Clamp(targetCard.HealthStatus / 20f, -3f, 5f) : 0f;
                float isOddPow = (visible && targetCard.Type == CardType.Unit && ((curPowInt & 1) != 0)) ? 1f : 0f;
                float rarityScore = visible ? GetRarityScore(targetCard.Group) : 0f;
                short grpId = (short)actions.Count;

                actions.Add(loc);
                AddActionRaw(actInts, actFloats, FeatureSpecV5.ActSelectPlace, tokIdx, rowTokIdx, leftTok, rightTok, grpId, 0,
                    rowPts / 50f, rowCnt / 9f, rowHaz, rowEntryTrap,
                    rowCnt > 0 ? (loc.CardIndex + 0.5f) / rowCnt : 0f,
                    (leftTok >= 0 && rightTok >= 0) ? 1f : 0f,
                    leftCrew / 3f, rightCrew / 3f,
                    isEnemy ? 1f : 0f,
                    curPow / 30f, effHpWithArmor / 30f, hpStat,
                    isOddPow, 1f, 0f, rarityScore);
            }

            int remainingCount = Math.Max(1, info.SelectCount - alreadySelected.Count);
            var enc = FinalizeDecision(ctx, builder, FeatureSpecV5.DecSelectPlace, triggerCardIdx, 0,
                remainingCount, false, info.Range, false, actions.Count, actInts, actFloats, histReserve);
            return (enc, actions);
        }

        public static (EncodedDecisionV5 Enc, List<int> Actions) EncodeSelectMenu(
            DecisionContextV5 ctx,
            MenuSelectCardInfo info,
            HashSet<int> alreadySelected)
        {
            var data = ctx.Data;
            int histReserve = ComputeHistoryReserve(ctx);
            var builder = new TokenBuilderV5(FeatureSpecV5.MaxPubTokens);

            bool isCoinBid = info.Title != null && info.Title.Contains("后手价值", StringComparison.Ordinal);
            short titleId = VocabV5.Instance.ClassifyMenuTitle(info.Title);
            short triggerCardIdx = 0;
            if (!isCoinBid)
            {
                string trigId = null;
                if (data.MyStay != null && data.MyStay.Count > 0 && data.MyStay[0] != null && !string.IsNullOrEmpty(data.MyStay[0].CardId))
                    trigId = data.MyStay[0].CardId;
                else if (!string.IsNullOrEmpty(ctx.Tracker?.ActiveTriggerCardId))
                    trigId = ctx.Tracker.ActiveTriggerCardId;
                else if (!string.IsNullOrEmpty(ctx.Tracker?.EnemyLastPlayedCardId))
                    trigId = ctx.Tracker.EnemyLastPlayedCardId;
                if (!string.IsNullOrEmpty(trigId))
                    triggerCardIdx = CardVocabV5.Instance.GetIndex(trigId);
            }

            int menuCount = info.SelectList?.Count ?? 0;
            int menuTokenCap = Math.Min(menuCount, 42);
            var optionTokenMap = new int[menuCount];
            Array.Fill(optionTokenMap, -1);

            for (int i = 0; i < menuCount; i++)
            {
                var card = info.SelectList[i];
                bool picked = alreadySelected.Contains(i);
                bool isEnemyOpt = !isCoinBid && IsEnemyMenuOption(card);
                short modalOptId = isCoinBid ? (short)0 : VocabV5.Instance.GetModalOptionId(card);
                short visOwner = isEnemyOpt ? FeatureSpecV5.VisOwnerEnemyVisible : FeatureSpecV5.VisOwnerMyNormal;
                if (card != null && card.IsCardBack) visOwner = FeatureSpecV5.VisOwnerEnemyHidden;

                if (i < menuTokenCap)
                {
                    int tokIdx = builder.AddCardToken(card, FeatureSpecV5.ZoneMenuOption,
                        posNorm: (i + 0.5f) / Math.Max(1, menuCount),
                        isSelectable: !picked,
                        isAlreadySelected: picked,
                        isTriggerSource: false,
                        maskHidden: card == null || card.IsCardBack,
                        modalOptId: modalOptId,
                        visOwner: visOwner,
                        deckOrderOrRowStatus: 0,
                        isCoinBidOption: isCoinBid);
                    optionTokenMap[i] = tokIdx;
                }
            }

            AddStandardZones(builder, data, null, null, null, ctx, isMulligan: false, histReserve: histReserve);

            var actions = new List<int>(menuCount + 1);
            var actInts = new List<short>((menuCount + 1) * FeatureSpecV5.ActIntDim);
            var actFloats = new List<float>((menuCount + 1) * FeatureSpecV5.ActFloatDim);

            if (info.IsCanOver)
            {
                actions.Add(-1);
                AddActionRaw(actInts, actFloats, FeatureSpecV5.ActMenuStop, -1, -1, -1, -1, 0, 0,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1f, 0f, 0f);
            }

            for (int i = 0; i < menuCount && actions.Count < FeatureSpecV5.MaxActions; i++)
            {
                if (alreadySelected.Contains(i)) continue;
                var card = info.SelectList[i];
                bool visible = card != null && !card.IsCardBack;
                bool isEnemyOpt = !isCoinBid && IsEnemyMenuOption(card);
                float numVal = visible ? (card.Strength + card.HealthStatus) : 0f;
                float bidNorm = (isCoinBid && visible) ? Math.Clamp(card.Strength / 15f, -1f, 3f) : 0f;
                float rarityScore = visible ? GetRarityScore(card.Group) : 0f;
                short grpId = (short)actions.Count;

                actions.Add(i);
                AddActionRaw(actInts, actFloats, FeatureSpecV5.ActSelectMenu, optionTokenMap[i], -1, -1, -1, grpId, 0,
                    0, 0, 0, 0, (i + 0.5f) / Math.Max(1, menuCount),
                    0, 0, 0, isEnemyOpt ? 1f : 0f, numVal / 30f, 0, 0,
                    bidNorm, 1f, 0f, rarityScore);
            }

            int remainingCount = Math.Max(1, info.SelectCount - alreadySelected.Count);
            var enc = FinalizeDecision(ctx, builder, FeatureSpecV5.DecSelectMenu, triggerCardIdx, titleId,
                remainingCount, info.IsCanOver, 0, isCoinBid, actions.Count, actInts, actFloats, histReserve);
            return (enc, actions);
        }

        public static (EncodedDecisionV5 Enc, List<RowPosition> Actions) EncodeSelectRow(
            DecisionContextV5 ctx,
            CardLocation selectCard,
            IList<RowPosition> rowPart)
        {
            var data = ctx.Data;
            int histReserve = ComputeHistoryReserve(ctx);
            var builder = new TokenBuilderV5(FeatureSpecV5.MaxPubTokens);
            AddStandardZones(builder, data, null, null, selectCard, ctx, isMulligan: false, histReserve: histReserve);

            short triggerCardIdx = ResolveCardIdxAt(data, selectCard);
            if (triggerCardIdx <= 1 && !string.IsNullOrEmpty(ctx.Tracker?.ActiveTriggerCardId))
                triggerCardIdx = CardVocabV5.Instance.GetIndex(ctx.Tracker.ActiveTriggerCardId);

            var actions = new List<RowPosition>(rowPart.Count);
            var actInts = new List<short>(rowPart.Count * FeatureSpecV5.ActIntDim);
            var actFloats = new List<float>(rowPart.Count * FeatureSpecV5.ActFloatDim);
            float logCnt = MathF.Log(Math.Max(1, rowPart.Count));
            float isSingle = rowPart.Count == 1 ? 1f : 0f;

            foreach (var rowPos in rowPart)
            {
                if (actions.Count >= FeatureSpecV5.MaxActions) break;
                int rowTokIdx = builder.GetRowStatusTokenIndex(rowPos);
                GetRowStats(data, rowPos, out float rowPts, out int rowCnt, out float rowHaz, out float rowEntryTrap, out float rowMax);

                actions.Add(rowPos);
                AddActionRaw(actInts, actFloats, FeatureSpecV5.ActSelectRow, rowTokIdx, rowTokIdx, -1, -1, 0, 0,
                    rowPts / 50f, rowCnt / 9f, rowHaz, rowEntryTrap,
                    0, 0, 0, 0, IsEnemyZone(rowPos) ? 1f : 0f,
                    rowPts / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f,
                    0f, isSingle, logCnt, 0f);
            }

            var enc = FinalizeDecision(ctx, builder, FeatureSpecV5.DecSelectRow, triggerCardIdx, 0,
                1, false, 0, false, actions.Count, actInts, actFloats, histReserve);
            return (enc, actions);
        }

        public static (EncodedDecisionV5 Enc, List<CardLocation> Actions) EncodePlayCard(
            DecisionContextV5 ctx,
            CardLocation stayLocation)
        {
            var data = ctx.Data;
            int histReserve = ComputeHistoryReserve(ctx);
            var builder = new TokenBuilderV5(FeatureSpecV5.MaxPubTokens);
            AddStandardZones(builder, data, null, null, stayLocation, ctx, isMulligan: false, histReserve: histReserve);

            var card = SafeGetCard(data, stayLocation);
            short triggerCardIdx = card != null ? CardVocabV5.Instance.GetIndex(card.CardId) : CardVocabV5.UnknownIdx;
            int primaryTok = builder.GetTokenIndex(stayLocation.RowPosition, stayLocation.CardIndex);

            CardUseInfo useInfo = CardUseInfo.MyRow;
            if (card != null && !string.IsNullOrEmpty(card.CardId) && GwentMap.CardMap.TryGetValue(card.CardId, out var info))
                useInfo = info.CardUseInfo;

            var placements = EnumerateAllPlacements(data, useInfo);
            var actions = new List<CardLocation>(Math.Max(1, placements.Count));
            var actInts = new List<short>(Math.Max(1, placements.Count) * FeatureSpecV5.ActIntDim);
            var actFloats = new List<float>(Math.Max(1, placements.Count) * FeatureSpecV5.ActFloatDim);
            float rarityScore = card != null ? GetRarityScore(card.Group) : 0f;

            if (placements.Count == 0)
            {
                actions.Add(new CardLocation { RowPosition = RowPosition.MyCemetery, CardIndex = 0 });
                AddActionRaw(actInts, actFloats, FeatureSpecV5.ActPlaceChained, primaryTok, -1, -1, -1, 0, 0,
                    0, 1f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0f, 1f, 0f, rarityScore);
            }
            else
            {
                float cardPow = card != null ? (card.Strength + card.HealthStatus) : 0f;
                int actualCount = Math.Min(placements.Count, FeatureSpecV5.MaxActions);
                float logCnt = MathF.Log(Math.Max(1, actualCount));
                float isSingle = actualCount == 1 ? 1f : 0f;

                for (int i = 0; i < actualCount; i++)
                {
                    var loc = placements[i];
                    actions.Add(loc);
                    AddPlacementAction(builder, data, actInts, actFloats,
                        FeatureSpecV5.ActPlaceChained, primaryTok, loc, 0, cardPow, rarityScore,
                        isSingleSlotGroup: isSingle, logGroupSize: logCnt);
                }
            }

            var enc = FinalizeDecision(ctx, builder, FeatureSpecV5.DecPlayCard, triggerCardIdx, 0,
                1, false, 0, false, actions.Count, actInts, actFloats, histReserve);
            return (enc, actions);
        }

        private static int ComputeHistoryReserve(DecisionContextV5 ctx)
        {
            if (ctx?.PublicHistory == null || ctx.PublicHistory.Count == 0) return 0;
            return Math.Min(ctx.PublicHistory.Count, FeatureSpecV5.MaxHistoryTokens);
        }

        private static List<CardLocation> EnumerateAllPlacements(ClientGameData data, CardUseInfo range)
        {
            var res = new List<CardLocation>(32);
            if (range == CardUseInfo.AnyPlace || range == CardUseInfo.MyPlace || range == CardUseInfo.EnemyPlace)
            {
                res.Add(new CardLocation { RowPosition = RowPosition.SpecialPlace, CardIndex = 0 });
                return res;
            }

            void AddAllRowSlots(RowPosition rp, IList<CardStatus> row)
            {
                int cnt = row.Count;
                if (cnt >= GwentGlobalSetting.RowMaxCount) return;
                for (int idx = 0; idx <= cnt; idx++)
                    res.Add(new CardLocation { RowPosition = rp, CardIndex = idx });
            }

            if (range == CardUseInfo.MyRow || range == CardUseInfo.AnyRow)
            {
                AddAllRowSlots(RowPosition.MyRow1, data.MyPlace[0]);
                AddAllRowSlots(RowPosition.MyRow2, data.MyPlace[1]);
                AddAllRowSlots(RowPosition.MyRow3, data.MyPlace[2]);
            }
            if (range == CardUseInfo.EnemyRow || range == CardUseInfo.AnyRow)
            {
                AddAllRowSlots(RowPosition.EnemyRow1, data.EnemyPlace[0]);
                AddAllRowSlots(RowPosition.EnemyRow2, data.EnemyPlace[1]);
                AddAllRowSlots(RowPosition.EnemyRow3, data.EnemyPlace[2]);
            }
            return res;
        }

        private static void AddPlacementAction(
            TokenBuilderV5 builder,
            ClientGameData data,
            List<short> actInts,
            List<float> actFloats,
            short kind,
            int primaryTok,
            CardLocation loc,
            short grpId,
            float cardPow,
            float rarityScore,
            float isSingleSlotGroup = 1f,
            float logGroupSize = 0f)
        {
            int rowTokIdx = builder.GetRowStatusTokenIndex(loc.RowPosition);
            GetRowStats(data, loc.RowPosition, out float rowPts, out int rowCnt, out float rowHaz, out float rowEntryTrap, out float rowMax);

            int leftTok = -1, rightTok = -1;
            float leftCrew = 0f, rightCrew = 0f;
            if (loc.RowPosition.IsOnPlace())
            {
                var row = data.GetRow(loc.RowPosition);
                if (row != null)
                {
                    if (loc.CardIndex - 1 >= 0 && loc.CardIndex - 1 < row.Count)
                    {
                        leftTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex - 1);
                        var lc = row[loc.CardIndex - 1];
                        leftCrew = (lc != null && !lc.Conceal && !lc.IsCardBack) ? lc.CrewCount : 0f;
                    }
                    if (loc.CardIndex >= 0 && loc.CardIndex < row.Count)
                    {
                        rightTok = builder.GetTokenIndex(loc.RowPosition, loc.CardIndex);
                        var rc = row[loc.CardIndex];
                        rightCrew = (rc != null && !rc.Conceal && !rc.IsCardBack) ? rc.CrewCount : 0f;
                    }
                }
            }

            bool isEnemy = IsEnemyZone(loc.RowPosition);
            float afterPlayGe25 = (!isEnemy && (rowPts + cardPow) >= 25f) ? 1f : 0f;

            AddActionRaw(actInts, actFloats, kind, primaryTok, rowTokIdx, leftTok, rightTok, grpId, 0,
                rowPts / 50f, rowCnt / 9f, rowHaz, rowEntryTrap,
                (loc.CardIndex + 0.5f) / Math.Max(1, rowCnt + 1),
                (leftTok >= 0 && rightTok >= 0) ? 1f : 0f,
                leftCrew / 3f, rightCrew / 3f,
                isEnemy ? 1f : 0f,
                cardPow / 30f, rowMax / 25f, rowPts >= 25f ? 1f : 0f,
                afterPlayGe25, isSingleSlotGroup, logGroupSize, rarityScore);
        }

        private static void AddStandardZones(
            TokenBuilderV5 b,
            ClientGameData data,
            HashSet<(RowPosition, int)> selectableLocs,
            HashSet<(RowPosition, int)> alreadySelectedLocs,
            CardLocation triggerLoc,
            DecisionContextV5 ctx,
            bool isMulligan,
            int histReserve)
        {
            bool IsSel(RowPosition r, int i) => selectableLocs != null && selectableLocs.Contains((r, i));
            bool IsAlr(RowPosition r, int i) => alreadySelectedLocs != null && alreadySelectedLocs.Contains((r, i));
            bool IsTrg(RowPosition r, int i) => triggerLoc != null && triggerLoc.RowPosition == r && triggerLoc.CardIndex == i;

            var tracker = ctx?.Tracker;
            short activeModalOptId = tracker?.ActiveModalOptId ?? (short)0;
            var mulliganBlacklist = isMulligan ? tracker?.MulliganBlacklist : null;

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

            int[] myRowPts = { data.MyRow1Point, data.MyRow2Point, data.MyRow3Point };
            int[] enRowPts = { data.EnemyRow1Point, data.EnemyRow2Point, data.EnemyRow3Point };
            for (int r = 0; r < 3; r++)
                b.AddRowStatusToken(MyRows[r], r, isEnemy: false, data.MyPlace[r], data.EnemyPlace[r], myRowPts[r], data.MyRowStatus[r]);
            for (int r = 0; r < 3; r++)
                b.AddRowStatusToken(EnemyRows[r], r, isEnemy: true, data.EnemyPlace[r], data.MyPlace[r], enRowPts[r], data.EnemyRowStatus[r]);

            for (int i = 0; i < data.MyStay.Count; i++)
            {
                bool isTrg = IsTrg(RowPosition.MyStay, i);
                b.AddLocatedCard(data.MyStay[i], RowPosition.MyStay, i, FeatureSpecV5.ZoneMyStay,
                    0f, IsSel(RowPosition.MyStay, i), IsAlr(RowPosition.MyStay, i), isTrg, false,
                    modalOptId: isTrg ? activeModalOptId : (short)0,
                    visOwner: FeatureSpecV5.VisOwnerMyNormal,
                    deckOrderOrRowStatus: 0);
            }

            for (int i = 0; i < data.MyHandCard.Count; i++)
            {
                var c = data.MyHandCard[i];
                bool bl = mulliganBlacklist != null && c != null && !string.IsNullOrEmpty(c.CardId) && mulliganBlacklist.Contains(c.CardId);
                b.AddLocatedCard(c, RowPosition.MyHand, i, FeatureSpecV5.ZoneMyHand,
                    (i + 0.5f) / Math.Max(1, data.MyHandCard.Count),
                    IsSel(RowPosition.MyHand, i), bl || IsAlr(RowPosition.MyHand, i), IsTrg(RowPosition.MyHand, i), false,
                    modalOptId: 0,
                    visOwner: FeatureSpecV5.VisOwnerMyNormal,
                    deckOrderOrRowStatus: 0);
            }

            if (data.IsMyLeader && data.MyLeader != null && data.MyLeader.Count > 0)
                b.AddLocatedCard(data.MyLeader[0], RowPosition.MyLeader, 0, FeatureSpecV5.ZoneMyLeader,
                    0f, IsSel(RowPosition.MyLeader, 0), IsAlr(RowPosition.MyLeader, 0), IsTrg(RowPosition.MyLeader, 0), false,
                    modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerMyNormal, deckOrderOrRowStatus: 0);

            if (data.IsEnemyLeader && data.EnemyLeader != null && data.EnemyLeader.Count > 0)
                b.AddLocatedCard(data.EnemyLeader[0], RowPosition.EnemyLeader, 0, FeatureSpecV5.ZoneEnemyLeader,
                    0f, IsSel(RowPosition.EnemyLeader, 0), IsAlr(RowPosition.EnemyLeader, 0), IsTrg(RowPosition.EnemyLeader, 0), false,
                    modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerEnemyVisible, deckOrderOrRowStatus: 0);

            for (int r = 0; r < 3; r++)
            {
                var rp = MyRows[r];
                short z = (short)(FeatureSpecV5.ZoneMyRow1 + r);
                short rowSt = (short)Math.Clamp((int)data.MyRowStatus[r], 0, 11);
                var row = data.MyPlace[r];
                for (int i = 0; i < row.Count; i++)
                {
                    var c = row[i];
                    bool vis = c != null && !c.Conceal;
                    int p = vis ? (c.Strength + c.HealthStatus) : int.MinValue;
                    bool isTrg = IsTrg(rp, i);
                    short vo = (c != null && c.Conceal) ? FeatureSpecV5.VisOwnerMyConcealed : FeatureSpecV5.VisOwnerMyNormal;
                    b.AddLocatedCard(c, rp, i, z, (i + 0.5f) / Math.Max(1, row.Count),
                        IsSel(rp, i), IsAlr(rp, i), isTrg, false,
                        modalOptId: isTrg ? activeModalOptId : (short)0,
                        visOwner: vo,
                        deckOrderOrRowStatus: rowSt,
                        isGlobalMax: vis && p == globalMax,
                        isGlobalMin: vis && p == globalMin,
                        isRowMax: vis && p == myRowMax[r],
                        isRowMin: vis && p == myRowMin[r]);
                }
            }
            for (int r = 0; r < 3; r++)
            {
                var rp = EnemyRows[r];
                short z = (short)(FeatureSpecV5.ZoneEnemyRow1 + r);
                short rowSt = (short)Math.Clamp((int)data.EnemyRowStatus[r], 0, 11);
                var row = data.EnemyPlace[r];
                for (int i = 0; i < row.Count; i++)
                {
                    var c = row[i];
                    bool mask = c == null || c.Conceal || c.IsCardBack;
                    int p = !mask ? (c.Strength + c.HealthStatus) : int.MinValue;
                    bool isTrg = IsTrg(rp, i);
                    short vo = mask ? FeatureSpecV5.VisOwnerEnemyHidden : FeatureSpecV5.VisOwnerEnemyVisible;
                    b.AddLocatedCard(c, rp, i, z, (i + 0.5f) / Math.Max(1, row.Count),
                        IsSel(rp, i), IsAlr(rp, i), isTrg, mask,
                        modalOptId: (!mask && isTrg) ? activeModalOptId : (short)0,
                        visOwner: vo,
                        deckOrderOrRowStatus: rowSt,
                        isGlobalMax: !mask && p == globalMax,
                        isGlobalMin: !mask && p == globalMin,
                        isRowMax: !mask && p == enRowMax[r],
                        isRowMin: !mask && p == enRowMin[r]);
                }
            }

            for (int i = 0; i < data.EnemyHandCard.Count; i++)
            {
                var c = data.EnemyHandCard[i];
                bool sel = IsSel(RowPosition.EnemyHand, i);
                bool revealed = c != null && c.IsReveal && !c.IsCardBack && !string.IsNullOrEmpty(c.CardId);
                if (revealed)
                {
                    b.AddLocatedCard(c, RowPosition.EnemyHand, i, FeatureSpecV5.ZoneEnemyHandPub,
                        (i + 0.5f) / Math.Max(1, data.EnemyHandCard.Count),
                        sel, IsAlr(RowPosition.EnemyHand, i), IsTrg(RowPosition.EnemyHand, i), maskHidden: false,
                        modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerEnemyHandRevealed, deckOrderOrRowStatus: 0);
                }
                else if (tracker != null && tracker.KnownEnemyHand.TryGetValue(i, out var bounced) &&
                         bounced != null && !bounced.IsCardBack && !bounced.Conceal && !string.IsNullOrEmpty(bounced.CardId))
                {
                    b.AddLocatedCard(bounced, RowPosition.EnemyHand, i, FeatureSpecV5.ZoneEnemyHandPub,
                        (i + 0.5f) / Math.Max(1, data.EnemyHandCard.Count),
                        sel, IsAlr(RowPosition.EnemyHand, i), IsTrg(RowPosition.EnemyHand, i), maskHidden: false,
                        modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerEnemyHandBounced, deckOrderOrRowStatus: 0);
                }
                else if (sel)
                {
                    b.AddLocatedCard(c, RowPosition.EnemyHand, i, FeatureSpecV5.ZoneEnemyHandPub,
                        (i + 0.5f) / Math.Max(1, data.EnemyHandCard.Count),
                        true, IsAlr(RowPosition.EnemyHand, i), IsTrg(RowPosition.EnemyHand, i), maskHidden: true,
                        modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerEnemyHidden, deckOrderOrRowStatus: 0);
                }
            }

            b.MarkHotEnd();

            int coldCardLimit = Math.Max(b.Count, FeatureSpecV5.MaxPubTokens - histReserve);
            int availCold = Math.Max(0, coldCardLimit - b.Count);

            var myCemGroups = CompressCards(data.MyCemetery, null, null);
            var enCemGroups = CompressCards(data.EnemyCemetery, null, null);
            var myDeckGroups = CompressCards(data.MyDeck, tracker?.KnownDeckTop, tracker?.KnownDeckBottom);

            int totalColdCards = myCemGroups.Count + enCemGroups.Count + myDeckGroups.Count;
            int myCemCap = myCemGroups.Count;
            int enCemCap = enCemGroups.Count;
            int myDeckCap = myDeckGroups.Count;
            if (totalColdCards > availCold)
            {
                myDeckCap = Math.Min(myDeckGroups.Count, Math.Min(24, availCold / 2));
                int rem = availCold - myDeckCap;
                myCemCap = Math.Min(myCemGroups.Count, rem / 2);
                enCemCap = Math.Min(enCemGroups.Count, rem - myCemCap);
                int leftover = availCold - (myDeckCap + myCemCap + enCemCap);
                if (leftover > 0 && myCemCap < myCemGroups.Count)
                {
                    int add = Math.Min(leftover, myCemGroups.Count - myCemCap);
                    myCemCap += add; leftover -= add;
                }
                if (leftover > 0 && enCemCap < enCemGroups.Count)
                {
                    int add = Math.Min(leftover, enCemGroups.Count - enCemCap);
                    enCemCap += add; leftover -= add;
                }
                if (leftover > 0 && myDeckCap < myDeckGroups.Count)
                {
                    int add = Math.Min(leftover, myDeckGroups.Count - myDeckCap);
                    myDeckCap += add;
                }
            }

            for (int i = 0; i < myCemCap && b.Count < coldCardLimit; i++)
            {
                var g = myCemGroups[i];
                b.AddCardToken(g.Representative, FeatureSpecV5.ZoneMyCemetery, 0f, false, false, false, false,
                    0, FeatureSpecV5.VisOwnerMyNormal, 0, copyCount: g.Count);
            }
            for (int i = 0; i < enCemCap && b.Count < coldCardLimit; i++)
            {
                var g = enCemGroups[i];
                b.AddCardToken(g.Representative, FeatureSpecV5.ZoneEnemyCemetery, 0f, false, false, false, false,
                    0, FeatureSpecV5.VisOwnerEnemyVisible, 0, copyCount: g.Count);
            }
            for (int i = 0; i < myDeckCap && b.Count < coldCardLimit; i++)
            {
                var g = myDeckGroups[i];
                bool bl = mulliganBlacklist != null && g.Representative != null &&
                          !string.IsNullOrEmpty(g.Representative.CardId) &&
                          mulliganBlacklist.Contains(g.Representative.CardId);
                b.AddCardToken(g.Representative, FeatureSpecV5.ZoneMyDeck, 0f, false, bl, false, false,
                    0, FeatureSpecV5.VisOwnerMyNormal, g.DeckOrderBucket, copyCount: g.Count);
            }
        }

        private readonly struct CompressedGroup
        {
            public readonly CardStatus Representative;
            public readonly int Count;
            public readonly short DeckOrderBucket;

            public CompressedGroup(CardStatus rep, int count, short deckBucket)
            {
                Representative = rep;
                Count = count;
                DeckOrderBucket = deckBucket;
            }
        }

        private readonly struct GroupKey : IEquatable<GroupKey>, IComparable<GroupKey>
        {
            public readonly short DeckOrderBucket;
            public readonly string CardId;
            public readonly Faction Faction;
            public readonly Group Group;
            public readonly CardType Type;
            public readonly int Strength;
            public readonly int HealthStatus;
            public readonly int Armor;
            public readonly int Countdown;
            public readonly bool IsCountdown;
            public readonly int CrewCount;
            public readonly bool IsLock;
            public readonly bool IsSpying;
            public readonly bool IsResilience;
            public readonly bool IsShield;
            public readonly bool IsDoomed;
            public readonly bool IsImmue;
            public readonly bool IsReveal;
            public readonly int EffectCounter;
            public readonly bool EffectUsedFlag;

            public GroupKey(CardStatus c, short deckOrderBucket)
            {
                DeckOrderBucket = deckOrderBucket;
                CardId = c.CardId ?? string.Empty;
                Faction = c.Faction;
                Group = c.Group;
                Type = c.Type;
                Strength = c.Strength;
                HealthStatus = c.HealthStatus;
                Armor = c.Armor;
                Countdown = c.Countdown;
                IsCountdown = c.IsCountdown;
                CrewCount = c.CrewCount;
                IsLock = c.IsLock;
                IsSpying = c.IsSpying;
                IsResilience = c.IsResilience;
                IsShield = c.IsShield;
                IsDoomed = c.IsDoomed;
                IsImmue = c.IsImmue;
                IsReveal = c.IsReveal;
                EffectCounter = c.EffectCounter;
                EffectUsedFlag = c.EffectUsedFlag;
            }

            public bool Equals(GroupKey other) =>
                DeckOrderBucket == other.DeckOrderBucket &&
                string.Equals(CardId, other.CardId, StringComparison.Ordinal) &&
                Faction == other.Faction &&
                Group == other.Group &&
                Type == other.Type &&
                Strength == other.Strength &&
                HealthStatus == other.HealthStatus &&
                Armor == other.Armor &&
                Countdown == other.Countdown &&
                IsCountdown == other.IsCountdown &&
                CrewCount == other.CrewCount &&
                IsLock == other.IsLock &&
                IsSpying == other.IsSpying &&
                IsResilience == other.IsResilience &&
                IsShield == other.IsShield &&
                IsDoomed == other.IsDoomed &&
                IsImmue == other.IsImmue &&
                IsReveal == other.IsReveal &&
                EffectCounter == other.EffectCounter &&
                EffectUsedFlag == other.EffectUsedFlag;

            public override bool Equals(object obj) => obj is GroupKey other && Equals(other);

            public override int GetHashCode()
            {
                var hc = new HashCode();
                hc.Add(DeckOrderBucket);
                hc.Add(CardId, StringComparer.Ordinal);
                hc.Add(Faction);
                hc.Add(Group);
                hc.Add(Type);
                hc.Add(Strength);
                hc.Add(HealthStatus);
                hc.Add(Armor);
                hc.Add(Countdown);
                hc.Add(IsCountdown);
                hc.Add(CrewCount);
                hc.Add(IsLock);
                hc.Add(IsSpying);
                hc.Add(IsResilience);
                hc.Add(IsShield);
                hc.Add(IsDoomed);
                hc.Add(IsImmue);
                hc.Add(IsReveal);
                hc.Add(EffectCounter);
                hc.Add(EffectUsedFlag);
                return hc.ToHashCode();
            }

            public int CompareTo(GroupKey other)
            {
                int aOrd = DeckOrderBucket == 0 ? 100 : DeckOrderBucket;
                int bOrd = other.DeckOrderBucket == 0 ? 100 : other.DeckOrderBucket;
                int cmp = aOrd.CompareTo(bOrd);
                if (cmp != 0) return cmp;
                cmp = string.CompareOrdinal(CardId, other.CardId);
                if (cmp != 0) return cmp;
                cmp = ((int)Faction).CompareTo((int)other.Faction);
                if (cmp != 0) return cmp;
                cmp = ((int)Group).CompareTo((int)other.Group);
                if (cmp != 0) return cmp;
                cmp = ((int)Type).CompareTo((int)other.Type);
                if (cmp != 0) return cmp;
                cmp = Strength.CompareTo(other.Strength);
                if (cmp != 0) return cmp;
                cmp = HealthStatus.CompareTo(other.HealthStatus);
                if (cmp != 0) return cmp;
                cmp = Armor.CompareTo(other.Armor);
                if (cmp != 0) return cmp;
                cmp = Countdown.CompareTo(other.Countdown);
                if (cmp != 0) return cmp;
                cmp = IsCountdown.CompareTo(other.IsCountdown);
                if (cmp != 0) return cmp;
                cmp = CrewCount.CompareTo(other.CrewCount);
                if (cmp != 0) return cmp;
                cmp = IsLock.CompareTo(other.IsLock);
                if (cmp != 0) return cmp;
                cmp = IsSpying.CompareTo(other.IsSpying);
                if (cmp != 0) return cmp;
                cmp = IsResilience.CompareTo(other.IsResilience);
                if (cmp != 0) return cmp;
                cmp = IsShield.CompareTo(other.IsShield);
                if (cmp != 0) return cmp;
                cmp = IsDoomed.CompareTo(other.IsDoomed);
                if (cmp != 0) return cmp;
                cmp = IsImmue.CompareTo(other.IsImmue);
                if (cmp != 0) return cmp;
                cmp = IsReveal.CompareTo(other.IsReveal);
                if (cmp != 0) return cmp;
                cmp = EffectCounter.CompareTo(other.EffectCounter);
                if (cmp != 0) return cmp;
                return EffectUsedFlag.CompareTo(other.EffectUsedFlag);
            }
        }

        private static List<CompressedGroup> CompressCards(
            IList<CardStatus> cards,
            IReadOnlyList<string> knownTop,
            IReadOnlyList<string> knownBottom)
        {
            var result = new List<CompressedGroup>();
            if (cards == null || cards.Count == 0) return result;

            var valid = new List<CardStatus>(cards.Count);
            for (int i = 0; i < cards.Count; i++)
            {
                var c = cards[i];
                if (c != null && !c.IsCardBack && !c.Conceal && !string.IsNullOrEmpty(c.CardId))
                    valid.Add(c);
            }
            if (valid.Count == 0) return result;

            valid.Sort((a, b) => new GroupKey(a, 0).CompareTo(new GroupKey(b, 0)));

            var buckets = new short[valid.Count];
            if (knownTop != null && knownTop.Count > 0)
            {
                for (int t = 0; t < Math.Min(knownTop.Count, PublicStateTrackerV5.MaxKnownDeckTop); t++)
                {
                    string targetId = knownTop[t];
                    for (int i = 0; i < valid.Count; i++)
                    {
                        if (buckets[i] == 0 && string.Equals(valid[i].CardId, targetId, StringComparison.Ordinal))
                        {
                            buckets[i] = (short)(FeatureSpecV5.DeckOrderTop1 + t);
                            break;
                        }
                    }
                }
            }
            if (knownBottom != null && knownBottom.Count > 0)
            {
                for (int b = 0; b < Math.Min(knownBottom.Count, PublicStateTrackerV5.MaxKnownDeckBottom); b++)
                {
                    string targetId = knownBottom[b];
                    for (int i = 0; i < valid.Count; i++)
                    {
                        if (buckets[i] == 0 && string.Equals(valid[i].CardId, targetId, StringComparison.Ordinal))
                        {
                            buckets[i] = (short)(FeatureSpecV5.DeckOrderBottom1 + b);
                            break;
                        }
                    }
                }
            }

            var grouped = new Dictionary<GroupKey, (CardStatus Rep, int Cnt)>(valid.Count);
            for (int i = 0; i < valid.Count; i++)
            {
                var c = valid[i];
                var key = new GroupKey(c, buckets[i]);
                if (grouped.TryGetValue(key, out var existing))
                    grouped[key] = (existing.Rep, existing.Cnt + 1);
                else
                    grouped[key] = (c, 1);
            }

            var keys = new List<GroupKey>(grouped.Keys);
            keys.Sort();
            for (int i = 0; i < keys.Count; i++)
            {
                var k = keys[i];
                var val = grouped[k];
                result.Add(new CompressedGroup(val.Rep, val.Cnt, k.DeckOrderBucket));
            }
            return result;
        }

        private static EncodedDecisionV5 FinalizeDecision(
            DecisionContextV5 ctx,
            TokenBuilderV5 pubBuilder,
            short decType,
            short triggerCardIdx,
            short menuTitleId,
            int selectRemaining,
            bool isCanOver,
            int splashRange,
            bool isCoinBid,
            int actLen,
            List<short> actInts,
            List<float> actFloats,
            int histReserve)
        {
            var data = ctx.Data;
            var tracker = ctx.Tracker;
            int facPair = ((int)ctx.MyFaction & 7) * 8 + ((int)ctx.EnemyFaction & 7);

            string myLeaderId = (data.MyLeader != null && data.MyLeader.Count > 0 && data.MyLeader[0] != null)
                ? data.MyLeader[0].CardId
                : tracker?.MyLeaderCardId;
            short myLeaderIdx = !string.IsNullOrEmpty(myLeaderId)
                ? CardVocabV5.Instance.GetIndex(myLeaderId) : CardVocabV5.PadIdx;

            string enLeaderId = (data.EnemyLeader != null && data.EnemyLeader.Count > 0 && data.EnemyLeader[0] != null)
                ? data.EnemyLeader[0].CardId
                : tracker?.EnemyLeaderCardId;
            short enLeaderIdx = !string.IsNullOrEmpty(enLeaderId)
                ? CardVocabV5.Instance.GetIndex(enLeaderId) : CardVocabV5.PadIdx;

            short enLastIdx = !string.IsNullOrEmpty(tracker?.EnemyLastPlayedCardId)
                ? CardVocabV5.Instance.GetIndex(tracker.EnemyLastPlayedCardId) : CardVocabV5.PadIdx;
            short enPrevIdx = !string.IsNullOrEmpty(tracker?.EnemyPrevPlayedCardId)
                ? CardVocabV5.Instance.GetIndex(tracker.EnemyPrevPlayedCardId) : CardVocabV5.PadIdx;

            short activeModalOptId = tracker?.ActiveModalOptId ?? (short)0;
            short activeSubStepIdx = (short)Math.Clamp(tracker?.ActiveSubStepIdx ?? 0, 0, 15);

            var gInts = new short[FeatureSpecV5.GlobalIntDim]
            {
                decType,
                triggerCardIdx,
                menuTitleId,
                (short)Math.Clamp(facPair, 0, 63),
                myLeaderIdx,
                enLeaderIdx,
                enLastIdx,
                enPrevIdx,
                activeModalOptId,
                activeSubStepIdx,
            };

            var g = new float[FeatureSpecV5.GlobalFloatDim];
            int roundIdx = Math.Clamp(ctx.SmallRound - 1, 0, 2);
            g[roundIdx] = 1f;
            g[3] = data.MyWinCount;
            g[4] = data.EnemyWinCount;
            bool mustWin = ctx.SmallRound >= 3 || data.EnemyWinCount >= 1;
            g[5] = mustWin ? 1f : 0f;
            g[6] = (ctx.SmallRound == 2 && data.MyWinCount == 1 && data.EnemyWinCount == 0) ? 1f : 0f;

            int myTot = data.MyRow1Point + data.MyRow2Point + data.MyRow3Point;
            int enTot = data.EnemyRow1Point + data.EnemyRow2Point + data.EnemyRow3Point;
            if (ctx.SmallRound == 1 && ctx.BalancePoint != 0)
            {
                if (ctx.IsBlueCoin && !HasCardOnPlace(data.MyPlace, CardId.LandOfAThousandFables))
                    myTot += ctx.BalancePoint;
                else if (!ctx.IsBlueCoin && !HasCardOnPlace(data.EnemyPlace, CardId.LandOfAThousandFables))
                    enTot += ctx.BalancePoint;
            }
            int diff = myTot - enTot;
            g[7] = myTot / 100f;
            g[8] = enTot / 100f;
            g[9] = Math.Clamp(diff / 50f, -4f, 4f);
            g[10] = MathF.Tanh(diff / 15f);
            g[11] = diff > 0 ? 1f : (diff < 0 ? -1f : 0f);

            int myPlayable = data.MyHandCard.Count + (data.IsMyLeader ? 1 : 0);
            int enPlayable = data.EnemyHandCount;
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

            float bp = ctx.BalancePoint;
            g[24] = Math.Clamp(bp / 10f, -2f, 4f);
            g[25] = Math.Clamp(bp / 30f, -1f, 2f);
            g[26] = MathF.Tanh(bp / 8f);
            g[27] = bp < 0f ? 1f : 0f;

            g[28] = Math.Clamp(selectRemaining / 5f, 0f, 3f);
            g[29] = isCanOver ? 1f : 0f;
            g[30] = splashRange / 3f;
            g[31] = ctx.TurnInRound / 20f;

            g[32] = data.MyRow1Point / 50f;
            g[33] = data.MyRow2Point / 50f;
            g[34] = data.MyRow3Point / 50f;
            g[35] = data.EnemyRow1Point / 50f;
            g[36] = data.EnemyRow2Point / 50f;
            g[37] = data.EnemyRow3Point / 50f;

            int myBoardCnt = 0, enBoardCnt = 0;
            float myMaxBoard = 0f, enMaxBoard = 0f;
            int myCarry = 0, enCarry = 0;
            int myIgniRows = 0, enIgniRows = 0;
            int mySpiesOnEnemy = 0, enSpiesOnMy = 0;
            int myConcealCnt = 0;
            int globalMaxPow = 0, globalMaxMy = 0, globalMaxEn = 0;

            int[] myRowPts = { data.MyRow1Point, data.MyRow2Point, data.MyRow3Point };
            int[] enRowPts = { data.EnemyRow1Point, data.EnemyRow2Point, data.EnemyRow3Point };

            for (int r = 0; r < 3; r++)
            {
                int mc = data.MyPlace[r].Count;
                int ec = data.EnemyPlace[r].Count;
                myBoardCnt += mc;
                enBoardCnt += ec;
                g[38 + r] = mc / 9f;
                g[41 + r] = ec / 9f;
                g[44 + r] = WeatherSign(data.MyRowStatus[r]);
                g[47 + r] = WeatherSign(data.EnemyRowStatus[r]);

                if (myRowPts[r] >= 25) myIgniRows++;
                if (enRowPts[r] >= 25) enIgniRows++;

                foreach (var c in data.MyPlace[r])
                {
                    if (c == null) continue;
                    int p = c.Strength + c.HealthStatus;
                    if (!c.Conceal && p > myMaxBoard) myMaxBoard = p;
                    if (c.IsResilience) myCarry += c.Strength + Math.Min(0, c.HealthStatus);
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
                    if (c == null || c.Conceal || c.IsCardBack) continue;
                    int p = c.Strength + c.HealthStatus;
                    if (p > enMaxBoard) enMaxBoard = p;
                    if (c.IsResilience) enCarry += c.Strength + Math.Min(0, c.HealthStatus);
                    if (c.IsSpying) mySpiesOnEnemy++;
                    if (p > globalMaxPow) { globalMaxPow = p; globalMaxMy = 0; globalMaxEn = 1; }
                    else if (p == globalMaxPow && globalMaxPow > 0) globalMaxEn++;
                }
            }

            float handUnitSum = 0f, handMaxUnit = 0f, handMinUnit = 999f;
            int handSpecials = 0, handGolds = 0, handSilvers = 0;
            var handIdCounts = new Dictionary<string, int>(16, StringComparer.Ordinal);
            foreach (var c in data.MyHandCard)
            {
                if (c == null) continue;
                if (!string.IsNullOrEmpty(c.CardId))
                    handIdCounts[c.CardId] = handIdCounts.GetValueOrDefault(c.CardId, 0) + 1;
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

            g[50] = handUnitSum / 50f;
            g[51] = handMaxUnit / 20f;
            g[52] = handSpecials / 5f;
            g[53] = myMaxBoard / 25f;
            g[54] = enMaxBoard / 25f;
            g[55] = (myMaxBoard - enMaxBoard) / 20f;
            g[56] = isCoinBid ? 1f : 0f;
            g[57] = ctx.MulliganRemaining / 3f;
            g[58] = myBoardCnt / 18f;
            g[59] = enBoardCnt / 18f;
            g[60] = (data.MyWinCount == 1 && data.EnemyWinCount == 0 && diff == 0 && data.IsEnemyPlayerPass) ? 1f : 0f;
            g[61] = (ctx.SmallRound == 2 && data.EnemyWinCount >= 1 && data.IsEnemyPlayerPass && myTot == 0 && enTot == 0) ? 1f : 0f;
            g[62] = (ctx.SmallRound == 2 && data.EnemyWinCount >= 1 && data.IsEnemyPlayerPass && myTot <= enTot && myConcealCnt == 0) ? 1f : 0f;
            g[63] = ctx.R1WinnerMe;
            g[64] = ctx.WentFirstThisRound ? 1f : 0f;

            int enSeenG = tracker?.EnemyBanishedGolds ?? 0;
            int enSeenS = tracker?.EnemyBanishedSilvers ?? 0;
            int enSeenC = tracker?.EnemyBanishedCoppers ?? 0;
            int enRevHand = 0;
            int knownUnrevEnemyHand = 0;

            void CountEnCard(CardStatus c)
            {
                if (c == null || c.Conceal || c.IsCardBack || string.IsNullOrEmpty(c.CardId)) return;
                if (c.CardId == CardId.LandOfAThousandFables) return;
                if (GwentMap.CardMap.TryGetValue(c.CardId, out var gi) && gi.IsDerive) return;
                if (c.Group == Group.Gold) enSeenG++;
                else if (c.Group == Group.Silver) enSeenS++;
                else if (c.Group == Group.Copper) enSeenC++;
            }

            for (int r = 0; r < 3; r++)
            {
                foreach (var c in data.EnemyPlace[r]) CountEnCard(c);
                foreach (var c in data.MyPlace[r])
                    if (c != null && c.IsSpying && !c.Conceal && !c.IsCardBack) CountEnCard(c);
            }
            foreach (var c in data.EnemyCemetery) CountEnCard(c);
            for (int i = 0; i < data.EnemyHandCard.Count; i++)
            {
                var c = data.EnemyHandCard[i];
                bool revealed = c != null && c.IsReveal && !c.IsCardBack && !string.IsNullOrEmpty(c.CardId);
                if (revealed)
                {
                    enRevHand++;
                    CountEnCard(c);
                }
                else if (tracker != null && tracker.KnownEnemyHand.TryGetValue(i, out var bounced) &&
                         bounced != null && !bounced.IsCardBack && !bounced.Conceal && !string.IsNullOrEmpty(bounced.CardId))
                {
                    knownUnrevEnemyHand++;
                    CountEnCard(bounced);
                }
            }

            g[65] = Math.Clamp(enSeenG / 4f, 0f, 1.5f);
            g[66] = Math.Clamp((4 - enSeenG) / 4f, 0f, 1f);
            g[67] = Math.Clamp(enSeenS / 6f, 0f, 1.5f);
            g[68] = Math.Clamp((6 - enSeenS) / 6f, 0f, 1f);
            g[69] = Math.Clamp(enSeenC / 15f, 0f, 1.5f);

            int dkGoldUnits = 0, dkGolds = 0, dkSilvers = 0, dkSpecials = 0;
            float dkMaxUnit = 0f, dkMinUnit = 999f;
            int dkBlacklistedCnt = 0;
            var deckIdSet = new HashSet<string>(StringComparer.Ordinal);
            var blSet = tracker?.MulliganBlacklist;
            if (data.MyDeck != null)
            {
                foreach (var c in data.MyDeck)
                {
                    if (c == null || string.IsNullOrEmpty(c.CardId)) continue;
                    deckIdSet.Add(c.CardId);
                    if (blSet != null && blSet.Contains(c.CardId)) dkBlacklistedCnt++;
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

            int mulliganBrickCnt = 0;
            foreach (var kv in handIdCounts)
            {
                if (blSet != null && blSet.Contains(kv.Key))
                    mulliganBrickCnt += kv.Value;
                else if (kv.Value >= 2 && deckIdSet.Contains(kv.Key))
                    mulliganBrickCnt += (kv.Value - 1);
            }

            g[70] = dkGoldUnits / 4f;
            g[71] = dkGolds / 4f;
            g[72] = dkSilvers / 6f;
            g[73] = dkSpecials / 10f;
            g[74] = dkMaxUnit / 20f;
            g[75] = dkMinUnit / 20f;
            g[76] = handGolds / 4f;
            g[77] = handSilvers / 6f;
            g[78] = handMinUnit / 20f;
            g[79] = Math.Clamp(myCarry / 20f, 0f, 3f);
            g[80] = Math.Clamp(enCarry / 20f, 0f, 3f);
            g[81] = enIgniRows / 3f;
            g[82] = myIgniRows / 3f;
            g[83] = globalMaxPow == 0 ? 0f : (globalMaxMy > 0 && globalMaxEn == 0 ? 1f : (globalMaxEn > 0 && globalMaxMy == 0 ? -1f : 0f));
            g[84] = Math.Clamp((globalMaxMy + globalMaxEn) / 4f, 0f, 2f);
            g[85] = Math.Clamp(enSpiesOnMy / 4f, 0f, 2f);
            g[86] = Math.Clamp(mySpiesOnEnemy / 4f, 0f, 2f);
            g[87] = enRevHand / 10f;

            int startAlch = tracker != null && tracker.StartingAlchemyInitialized
                ? tracker.StartingAlchemyCount
                : CountVisibleMyAlchemyFallback(data);
            g[88] = Math.Clamp(startAlch / 12f, 0f, 3f);
            g[89] = Math.Clamp((tracker?.MyBeastsPlayedCount ?? 0) / 6f, 0f, 3f);
            g[90] = Math.Clamp((tracker?.MyConsumeCount ?? 0) / 10f, 0f, 3f);
            g[91] = Math.Clamp((blSet?.Count ?? 0) / 3f, 0f, 2f);
            g[92] = (data.MyDeck != null && data.MyDeck.Count > 0)
                ? Math.Clamp((float)dkBlacklistedCnt / data.MyDeck.Count, 0f, 1f) : 0f;
            g[93] = Math.Clamp(knownUnrevEnemyHand / 5f, 0f, 3f);
            g[94] = Math.Clamp((tracker?.EnemyShuffledToDeckCount ?? 0) / 5f, 0f, 3f);
            g[95] = Math.Clamp(mulliganBrickCnt / 5f, 0f, 3f);

            int historyEncoded = 0;
            if (histReserve > 0 && ctx.PublicHistory != null)
            {
                var hist = ctx.PublicHistory;
                int total = hist.Count;
                int start = Math.Max(0, total - histReserve);
                int nHist = total - start;
                for (int k = 0; k < nHist; k++)
                {
                    var ev = hist[start + k];
                    if (pubBuilder.AddHistoryToken(ev, ctx.MySeat, ctx.SmallRound, k, nHist) >= 0)
                        historyEncoded++;
                }
            }

            int privLen = 0;
            short[] privInts = Array.Empty<short>();
            float[] privFloats = Array.Empty<float>();
            if (ctx.PrivilegedProvider != null)
            {
                var (enHand, enDeck, enPlace) = ctx.PrivilegedProvider();
                var pb = new TokenBuilderV5(FeatureSpecV5.MaxPrivTokens);
                if (enHand != null)
                {
                    for (int i = 0; i < enHand.Count; i++)
                    {
                        var gc = enHand[i];
                        if (gc?.Status != null)
                            pb.AddCardToken(gc.Status, FeatureSpecV5.ZonePrivEnemyHand,
                                (i + 0.5f) / Math.Max(1, enHand.Count),
                                false, false, false, maskHidden: false,
                                modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerEnemyHidden, deckOrderOrRowStatus: 0);
                    }
                }
                if (enPlace != null)
                {
                    for (int r = 0; r < enPlace.Length && r < 3; r++)
                    {
                        var row = enPlace[r];
                        if (row == null) continue;
                        for (int i = 0; i < row.Count; i++)
                        {
                            var gc = row[i];
                            if (gc?.Status != null && gc.Status.Conceal)
                            {
                                pb.AddCardToken(gc.Status, FeatureSpecV5.ZonePrivEnemyAmbush,
                                    (i + 0.5f) / Math.Max(1, row.Count),
                                    false, false, false, maskHidden: false,
                                    modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerEnemyHidden,
                                    deckOrderOrRowStatus: (short)(r + 1));
                            }
                        }
                    }
                }
                if (enDeck != null)
                {
                    var sortedEnDeck = enDeck
                        .Where(gc => gc?.Status != null && !string.IsNullOrEmpty(gc.Status.CardId))
                        .OrderBy(gc => gc.Status.CardId, StringComparer.Ordinal);
                    foreach (var gc in sortedEnDeck)
                        pb.AddCardToken(gc.Status, FeatureSpecV5.ZonePrivEnemyDeck, 0f,
                            false, false, false, maskHidden: false,
                            modalOptId: 0, visOwner: FeatureSpecV5.VisOwnerEnemyHidden, deckOrderOrRowStatus: 0);
                }
                privLen = pb.Count;
                privInts = pb.ToIntsArray();
                privFloats = pb.ToFloatsArray();
            }

            return new EncodedDecisionV5
            {
                GlobalInts = gInts,
                GlobalFloats = g,
                PubLen = pubBuilder.Count,
                PubHotLen = pubBuilder.HotLen,
                PubInts = pubBuilder.ToIntsArray(),
                PubFloats = pubBuilder.ToFloatsArray(),
                PrivLen = privLen,
                PrivInts = privInts,
                PrivFloats = privFloats,
                ActLen = actLen,
                ActInts = actInts.ToArray(),
                ActFloats = actFloats.ToArray(),
                HistoryRequested = histReserve,
                HistoryEncoded = historyEncoded,
            };
        }

        private static int CountVisibleMyAlchemyFallback(ClientGameData data)
        {
            int cnt = 0;
            void Scan(IList<CardStatus> list)
            {
                if (list == null) return;
                for (int i = 0; i < list.Count; i++)
                {
                    var c = list[i];
                    if (c != null && !string.IsNullOrEmpty(c.CardId) &&
                        GwentMap.CardMap.TryGetValue(c.CardId, out var gi) &&
                        gi.Categories != null && gi.Categories.Contains(Categorie.Alchemy))
                        cnt++;
                }
            }
            Scan(data.MyHandCard);
            Scan(data.MyDeck);
            Scan(data.MyCemetery);
            return cnt;
        }

        private static float WeatherSign(RowStatus status) => status switch
        {
            RowStatus.None => 0f,
            RowStatus.GoldenFroth or RowStatus.FullMoon => -1f,
            _ => 1f,
        };

        private static float GetRarityScore(Group grp) => grp switch
        {
            Group.Gold => 1.0f,
            Group.Leader => 0.8f,
            Group.Silver => 0.5f,
            _ => 0.0f,
        };

        private static void AddActionRaw(
            List<short> ints, List<float> floats,
            short kind, int primaryTok, int targetRowTok, int leftNbr, int rightNbr, short cardGroupId, short isVoluntaryDiscard,
            float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7,
            float f8, float f9, float f10, float f11, float f12, float f13, float f14, float f15)
        {
            ints.Add(kind);
            ints.Add((short)primaryTok);
            ints.Add((short)targetRowTok);
            ints.Add((short)leftNbr);
            ints.Add((short)rightNbr);
            ints.Add(cardGroupId);
            ints.Add(isVoluntaryDiscard);

            floats.Add(f0); floats.Add(f1); floats.Add(f2); floats.Add(f3);
            floats.Add(f4); floats.Add(f5); floats.Add(f6); floats.Add(f7);
            floats.Add(f8); floats.Add(f9); floats.Add(f10); floats.Add(f11);
            floats.Add(f12); floats.Add(f13); floats.Add(f14); floats.Add(f15);
        }

        private static short ResolveCardIdxAt(ClientGameData data, CardLocation loc)
        {
            var c = SafeGetCard(data, loc);
            if (c == null || c.Conceal || c.IsCardBack || string.IsNullOrEmpty(c.CardId)) return 0;
            return CardVocabV5.Instance.GetIndex(c.CardId);
        }

        private static CardStatus SafeGetCard(ClientGameData data, CardLocation loc)
        {
            if (loc == null) return null;
            var row = data.GetRow(loc.RowPosition);
            if (row == null || loc.CardIndex < 0 || loc.CardIndex >= row.Count) return null;
            return row[loc.CardIndex];
        }

        private static bool IsEnemyZone(RowPosition rp) =>
            rp == RowPosition.EnemyRow1 || rp == RowPosition.EnemyRow2 || rp == RowPosition.EnemyRow3 ||
            rp == RowPosition.EnemyHand || rp == RowPosition.EnemyLeader || rp == RowPosition.EnemyCemetery;

        private static void GetRowStats(
            ClientGameData data, RowPosition rp,
            out float pts, out int cnt, out float haz, out float isEntryTrap, out float maxUnit)
        {
            pts = 0f; cnt = 0; haz = 0f; isEntryTrap = 0f; maxUnit = 0f;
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
            haz = WeatherSign(st);
            isEntryTrap = (st == RowStatus.BloodMoon || st == RowStatus.PitTrap) ? 1f : 0f;
            foreach (var c in row)
            {
                if (c != null && (!enemy || (!c.Conceal && !c.IsCardBack)))
                    maxUnit = MathF.Max(maxUnit, c.Strength + c.HealthStatus);
            }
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

        private sealed class TokenBuilderV5
        {
            private readonly int _cap;
            private readonly List<short> _ints;
            private readonly List<float> _floats;
            private readonly Dictionary<(RowPosition, int), int> _locMap = new Dictionary<(RowPosition, int), int>();
            private readonly Dictionary<RowPosition, int> _rowStatusMap = new Dictionary<RowPosition, int>();

            public int Count { get; private set; }
            public int HotLen { get; private set; }

            public TokenBuilderV5(int cap = FeatureSpecV5.MaxPubTokens)
            {
                _cap = cap;
                _ints = new List<short>(Math.Min(cap, 96) * FeatureSpecV5.TokIntDim);
                _floats = new List<float>(Math.Min(cap, 96) * FeatureSpecV5.TokFloatDim);
            }

            public void MarkHotEnd() => HotLen = Count;

            public int GetTokenIndex(RowPosition rp, int cardIndex) =>
                _locMap.TryGetValue((rp, cardIndex), out int idx) ? idx : -1;

            public int GetRowStatusTokenIndex(RowPosition rp) =>
                _rowStatusMap.TryGetValue(rp, out int idx) ? idx : -1;

            public int AddRowStatusToken(
                RowPosition rp,
                int rowIdx,
                bool isEnemy,
                IList<CardStatus> rowCards,
                IList<CardStatus> oppositeRowCards,
                int rowPts,
                RowStatus rowStatus)
            {
                if (Count >= _cap) return -1;
                int idx = Count++;
                _rowStatusMap[rp] = idx;

                short stEnum = (short)Math.Clamp((int)rowStatus, 0, 11);
                _ints.Add(CardVocabV5.PadIdx);
                _ints.Add(FeatureSpecV5.ZoneRowStatus);
                _ints.Add(0);
                _ints.Add(0);
                _ints.Add(0);
                _ints.Add(0);
                _ints.Add(isEnemy ? FeatureSpecV5.VisOwnerEnemyVisible : FeatureSpecV5.VisOwnerMyNormal);
                _ints.Add(stEnum);

                int cnt = rowCards?.Count ?? 0;
                int maxP = 0, minP = int.MaxValue;
                int damaged = 0, boosted = 0, beastsVamps = 0, armorSum = 0;
                int concealedCnt = 0, oddCnt = 0, evenCnt = 0, shieldCnt = 0, spyingCnt = 0;

                if (rowCards != null)
                {
                    for (int i = 0; i < rowCards.Count; i++)
                    {
                        var c = rowCards[i];
                        if (c == null) continue;
                        if (isEnemy && (c.Conceal || c.IsCardBack))
                        {
                            concealedCnt++;
                            continue;
                        }
                        if (!isEnemy && c.Conceal)
                        {
                            concealedCnt++;
                            continue;
                        }
                        int p = c.Strength + c.HealthStatus;
                        if (p > maxP) maxP = p;
                        if (p < minP) minP = p;
                        if (c.HealthStatus < 0) damaged++;
                        else if (c.HealthStatus > 0) boosted++;
                        if (c.Armor > 0) armorSum += c.Armor;
                        if (c.IsShield) shieldCnt++;
                        if (c.IsSpying) spyingCnt++;
                        if ((p & 1) != 0) oddCnt++; else evenCnt++;
                        if (!string.IsNullOrEmpty(c.CardId) &&
                            GwentMap.CardMap.TryGetValue(c.CardId, out var gi) &&
                            gi.Categories != null &&
                            (gi.Categories.Contains(Categorie.Beast) || gi.Categories.Contains(Categorie.Vampire)))
                        {
                            beastsVamps++;
                        }
                    }
                }
                if (minP == int.MaxValue) minP = 0;

                int wildHuntRidersOpp = 0;
                if (oppositeRowCards != null)
                {
                    for (int i = 0; i < oppositeRowCards.Count; i++)
                    {
                        var c = oppositeRowCards[i];
                        if (c == null || c.IsLock || c.Conceal || c.IsCardBack) continue;
                        if (string.Equals(c.CardId, CardId.WildHuntRider, StringComparison.Ordinal))
                            wildHuntRidersOpp++;
                    }
                }

                float wSign = WeatherSign(rowStatus);
                float isEntryTrap = (rowStatus == RowStatus.BloodMoon || rowStatus == RowStatus.PitTrap) ? 1f : 0f;

                _floats.Add(rowPts / 50f);
                _floats.Add(cnt / 9f);
                _floats.Add(maxP / 25f);
                _floats.Add(minP / 25f);
                _floats.Add(rowPts >= 25 ? 1f : 0f);
                _floats.Add(damaged / 9f);
                _floats.Add(boosted / 9f);
                _floats.Add(beastsVamps / 9f);
                _floats.Add(Math.Clamp(armorSum / 20f, 0f, 4f));
                _floats.Add(Math.Clamp(wildHuntRidersOpp / 3f, 0f, 3f));
                _floats.Add(isEnemy ? 1f : 0f);
                _floats.Add(rowIdx / 2f);
                _floats.Add(wSign);
                _floats.Add(isEntryTrap);
                _floats.Add(cnt >= GwentGlobalSetting.RowMaxCount ? 1f : 0f);
                _floats.Add(concealedCnt / 3f);
                _floats.Add(oddCnt / 9f);
                _floats.Add(evenCnt / 9f);
                _floats.Add(shieldCnt / 9f);
                _floats.Add(spyingCnt / 9f);
                for (int k = 20; k < FeatureSpecV5.TokFloatDim; k++) _floats.Add(0f);

                return idx;
            }

            public int AddLocatedCard(
                CardStatus card, RowPosition rp, int cardIdx, short zoneId,
                float posNorm, bool isSelectable, bool isAlreadySelected, bool isTriggerSource, bool maskHidden,
                short modalOptId, short visOwner, short deckOrderOrRowStatus,
                bool isGlobalMax = false, bool isGlobalMin = false, bool isRowMax = false, bool isRowMin = false)
            {
                int idx = AddCardToken(card, zoneId, posNorm, isSelectable, isAlreadySelected, isTriggerSource, maskHidden,
                    modalOptId, visOwner, deckOrderOrRowStatus, isGlobalMax, isGlobalMin, isRowMax, isRowMin);
                if (idx >= 0) _locMap[(rp, cardIdx)] = idx;
                return idx;
            }

            public int AddCardToken(
                CardStatus card, short zoneId, float posNorm,
                bool isSelectable, bool isAlreadySelected, bool isTriggerSource, bool maskHidden,
                short modalOptId, short visOwner, short deckOrderOrRowStatus,
                bool isGlobalMax = false, bool isGlobalMin = false, bool isRowMax = false, bool isRowMin = false,
                int copyCount = 1, bool isCoinBidOption = false)
            {
                if (Count >= _cap) return -1;
                int idx = Count++;

                bool isPrivZone = zoneId == FeatureSpecV5.ZonePrivEnemyHand ||
                                  zoneId == FeatureSpecV5.ZonePrivEnemyDeck ||
                                  zoneId == FeatureSpecV5.ZonePrivEnemyAmbush;
                bool effectiveMask = maskHidden || card == null || (!isPrivZone && card.IsCardBack);

                short cIdx = CardVocabV5.UnknownIdx;
                short fac = 0, grp = 0, typ = 0;
                float curPow = 0f, baseStr = 0f, hpStat = 0f, armor = 0f, cd = 0f, isCd = 0f, crew = 0f;
                float locked = 0f, spying = 0f, resil = 0f, shield = 0f, doomed = 0f, immune = 0f, conceal = 0f, reveal = 0f, dwSpy = 0f;
                float isOddPow = 0f, effectCounterOrBid = 0f, effectUsed = 0f;

                if (!effectiveMask && !string.IsNullOrEmpty(card.CardId))
                {
                    cIdx = CardVocabV5.Instance.GetIndex(card.CardId);
                    fac = (short)Math.Clamp((int)card.Faction, 0, 7);
                    grp = (short)Math.Clamp((int)card.Group, 0, 5);
                    typ = (short)Math.Clamp((int)card.Type, 0, 3);
                    int powInt = card.Strength + card.HealthStatus;
                    baseStr = Math.Clamp(card.Strength / 20f, -1f, 5f);
                    hpStat = Math.Clamp(card.HealthStatus / 20f, -3f, 5f);
                    curPow = Math.Clamp(powInt / 20f, -2f, 6f);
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
                    isOddPow = (card.Type == CardType.Unit && ((powInt & 1) != 0)) ? 1f : 0f;
                    effectCounterOrBid = isCoinBidOption
                        ? Math.Clamp(card.Strength / 15f, -1f, 3f)
                        : Math.Clamp(card.EffectCounter / 10f, -2f, 5f);
                    effectUsed = (!isCoinBidOption && card.EffectUsedFlag) ? 1f : 0f;
                }
                else if (card != null)
                {
                    conceal = (card.Conceal || card.IsCardBack) ? 1f : 0f;
                    fac = (short)Math.Clamp((int)card.DeckFaction, 0, 7);
                }

                _ints.Add(cIdx);
                _ints.Add(zoneId);
                _ints.Add(fac);
                _ints.Add(grp);
                _ints.Add(typ);
                _ints.Add(modalOptId);
                _ints.Add(visOwner);
                _ints.Add(deckOrderOrRowStatus);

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
                _floats.Add(Math.Clamp(copyCount / 3f, 0f, 5f));
                _floats.Add(isOddPow);
                _floats.Add(effectCounterOrBid);
                _floats.Add(effectUsed);

                return idx;
            }

            public int AddHistoryToken(in PublicTurnEvent ev, int mySeat, int curRound, int idxInWindow, int windowLen)
            {
                if (Count >= _cap) return -1;
                int idx = Count++;

                bool noCardId = ev.Kind == PublicEventKind.Pass
                    || ev.Kind == PublicEventKind.ConcealedPlay
                    || ev.Kind == PublicEventKind.WeatherApply
                    || string.IsNullOrEmpty(ev.CardId);
                short cIdx = noCardId ? CardVocabV5.UnknownIdx : CardVocabV5.Instance.GetIndex(ev.CardId);
                short fac = (short)Math.Clamp((int)ev.Faction, 0, 7);
                short grp = noCardId ? (short)0 : (short)Math.Clamp((int)ev.Group, 0, 5);
                short typ = noCardId ? (short)0 : (short)Math.Clamp((int)ev.CardType, 0, 3);
                short kindId = (short)Math.Clamp((int)ev.Kind, 0, 127);
                short visOwner = (ev.ActorSeat == mySeat) ? FeatureSpecV5.VisOwnerMyNormal : FeatureSpecV5.VisOwnerEnemyVisible;
                short rowOrWeather = ev.Kind == PublicEventKind.WeatherApply
                    ? (short)Math.Clamp((int)ev.EffectivePower, 0, 11)
                    : (ev.TargetRow >= 0 && ev.TargetRow <= 2 ? (short)(12 + ev.TargetRow) : (short)0);

                _ints.Add(cIdx);
                _ints.Add(FeatureSpecV5.ZoneHistoryEvent);
                _ints.Add(fac);
                _ints.Add(grp);
                _ints.Add(typ);
                _ints.Add(kindId);
                _ints.Add(visOwner);
                _ints.Add(rowOrWeather);

                float powNorm = noCardId ? 0f : Math.Clamp(ev.EffectivePower / 20f, -2f, 6f);
                float isMe = (ev.ActorSeat == mySeat) ? 1f : -1f;
                float roundNorm = ev.Round / 3f;
                float turnNorm = Math.Clamp(ev.TurnInRound / 20f, 0f, 1.5f);
                float chronoPos = (idxInWindow + 0.5f) / Math.Max(1, windowLen);
                float recency = (windowLen - 1 - idxInWindow) / (float)FeatureSpecV5.MaxHistoryTokens;
                float sameRound = (ev.Round == curRound) ? 1f : 0f;
                float seatDiffBefore = Math.Clamp((mySeat == 0 ? ev.ScoreDiffP0 : -ev.ScoreDiffP0) / 40f, -2f, 2f);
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
                _floats.Add(ev.TargetRow == 0 ? 1f : 0f);
                _floats.Add(ev.TargetRow == 1 ? 1f : 0f);
                _floats.Add(ev.TargetRow == 2 ? 1f : 0f);
                _floats.Add(ev.IsForcedPass ? 1f : 0f);
                for (int k = 1; k <= 12; k++)
                    _floats.Add((int)ev.Kind == k ? 1f : 0f);
                _floats.Add(ev.Kind == PublicEventKind.WeatherApply ? Math.Clamp(ev.EffectivePower / 12f, 0f, 1f) : 0f);
                _floats.Add(0f);

                return idx;
            }

            public short[] ToIntsArray() => _ints.ToArray();
            public float[] ToFloatsArray() => _floats.ToArray();
        }
    }
}
