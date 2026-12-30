namespace Cynthia.Card
{
    public enum PublicEventKind : byte
    {
        None = 0,
        PlayCard = 1,
        PlayLeader = 2,
        PlayChain = 3,
        Discard = 4,
        Pass = 5,
        ConcealedPlay = 6,
        BounceToHand = 7,
        RevealCard = 8,
        Banish = 9,
        WeatherApply = 10,
        AmbushFlip = 11,
        ShuffleToDeck = 12,
    }

    /// <summary>
    /// Immutable, strictly causal, strictly public match event emitted at authoritative server action resolution.
    /// Concealed Ambush cards emit Kind=ConcealedPlay with CardId=null and zero identity-derived fields;
    /// events are NEVER retroactively mutated when ambushes flip or rounds conclude.
    /// </summary>
    public readonly struct PublicTurnEvent
    {
        public readonly int SeqId;
        public readonly byte Round;           // 1, 2, 3
        public readonly byte TurnInRound;     // monotonic within small round
        public readonly byte ActorSeat;       // 0 or 1
        public readonly PublicEventKind Kind;
        public readonly string CardId;        // null for Pass or ConcealedPlay
        public readonly byte Faction;         // card faction or actor deck faction for Pass/Concealed
        public readonly byte Group;           // 0 for Pass/Concealed
        public readonly byte CardType;        // 0 for Pass/Concealed
        public readonly short EffectivePower; // snapshot at emission time (0 for Pass/Concealed/Special)
        public readonly sbyte TargetRow;      // 0..2 board row or -1 for Special/Pass/Discard
        public readonly short ScoreDiffP0;    // (P0 total - P1 total) BEFORE this event
        public readonly byte ActorHandBefore; // actor hand count before action
        public readonly byte OtherHandBefore; // opponent hand count before action
        public readonly bool IsForcedPass;

        public PublicTurnEvent(
            int seqId,
            byte round,
            byte turnInRound,
            byte actorSeat,
            PublicEventKind kind,
            string cardId,
            byte faction,
            byte group,
            byte cardType,
            short effectivePower,
            sbyte targetRow,
            short scoreDiffP0,
            byte actorHandBefore,
            byte otherHandBefore,
            bool isForcedPass = false)
        {
            SeqId = seqId;
            Round = round;
            TurnInRound = turnInRound;
            ActorSeat = actorSeat;
            Kind = kind;
            CardId = cardId;
            Faction = faction;
            Group = group;
            CardType = cardType;
            EffectivePower = effectivePower;
            TargetRow = targetRow;
            ScoreDiffP0 = scoreDiffP0;
            ActorHandBefore = actorHandBefore;
            OtherHandBefore = otherHandBefore;
            IsForcedPass = isForcedPass;
        }
    }
}
