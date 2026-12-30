using System.Linq;
using System.Threading.Tasks;
using Alsein.Extensions;

namespace Cynthia.Card
{
    [CardEffectId("70139")]//树人野猪 TreantBoar
    public class TreantBoar : CardEffect
    {//
        public TreantBoar(GameCard card) : base(card) { }
        public override async Task<int> CardPlayEffect(bool isSpying, bool isReveal)
        {
            int rcount = 1;

            for(var i = 0; i < rcount;i++)
            {
                var result = await Game.GetSelectPlaceCards(Card);
                if (!result.Any()) return 0;
                var target1 = result[0];
                var targetRow = TurnType.My.GetRow();
                var row = target1.Status.CardRow;
                targetRow.Remove(row.IsMyRow() ? row : row.Mirror());
                var leftNeighbors = target1.GetRangeCard(1, GetRangeType.HollowLeft).ToList();
                var rightNeighbors = target1.GetRangeCard(1, GetRangeType.HollowRight).ToList();
                await target1.Effect.Damage(3, Card);
                if (!target1.IsAliveOnPlance())
                {
                    rcount = 2;
                }

                if (leftNeighbors.Count != 0 && leftNeighbors[0].Status.CardRow.IsOnPlace() && !leftNeighbors[0].Status.Conceal)
                {
                    var leftCard = leftNeighbors[0];
                    var canMoveRow = targetRow.Where(x => Game.RowToList(leftCard.PlayerIndex, x).Count < Game.RowMaxCount);
                    if (canMoveRow.TryMessOne(out var target, Game.RNG))
                    {
                        await leftCard.Effect.Move(new CardLocation(target, Game.RowToList(leftCard.PlayerIndex, target).Count), Card);
                    }
                }
                if (rightNeighbors.Count != 0 && rightNeighbors[0].Status.CardRow.IsOnPlace() && !rightNeighbors[0].Status.Conceal)
                {
                    var rightCard = rightNeighbors[0];
                    var canMoveRow = targetRow.Where(x => Game.RowToList(rightCard.PlayerIndex, x).Count < Game.RowMaxCount);
                    if (canMoveRow.TryMessOne(out var target, Game.RNG))
                    {
                        await rightCard.Effect.Move(new CardLocation(target, Game.RowToList(rightCard.PlayerIndex, target).Count), Card);
                    }
                }
            }

            return 0;
            
        }
    }
}
