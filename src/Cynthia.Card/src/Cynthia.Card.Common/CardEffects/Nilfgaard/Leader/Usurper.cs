using System.Linq;
using System.Threading.Tasks;
using Alsein.Extensions;

namespace Cynthia.Card
{
    [CardEffectId("31004")]//篡位者
    public class Usurper : CardEffect
    {//间谍。生成对方阵营的1张非间谍领袖牌，使其获得1点增益。
        public Usurper(GameCard card) : base(card) { }
        public override async Task<int> CardPlayEffect(bool isSpying, bool isReveal)
        {
            // Usurper is a Spy (EnemyRow): Card.PlayerIndex is the opponent, AnotherPlayer is the caster.
            var caster = AnotherPlayer;
            var opponentFaction = Game.PlayerBaseDeck[PlayerIndex].Leader.Faction;
            var createCards = GwentMap.GetGenerateCardsId(
                x => x.Group == Group.Leader &&
                    x.Faction == opponentFaction &&
                    x.CardInfo().CardUseInfo != CardUseInfo.EnemyRow &&
                    x.CardId != CardId.Usurper);
            var count = await Game.CreateAndMoveStay(
                caster,
                createCards.ToArray(),
                1, source: Card);
            if (count == 0) return 0;
            await Game.RowToList(caster, RowPosition.MyStay).First().Effect.Boost(1, Card);
            return 1;
        }
    }
}
