using System;
using System.Linq;
using System.Collections.Generic;
using System.Threading.Tasks;
using Microsoft.AspNetCore.SignalR;
using Cynthia.Card.AI;

namespace Cynthia.Card.Server
{
    public class GwentMatchs
    {
        public IList<GwentRoom> GwentRooms { get; set; } = new List<GwentRoom>();
        private Func<IHubContext<GwentHub>> _hub;
        private GwentCardDataService _gwentCardTypeServic;
        private GwentServerService _gwentService;
        public GwentMatchs(Func<IHubContext<GwentHub>> hub, GwentCardDataService gwentCardTypeService, GwentServerService gwentService)
        {
            _hub = hub;
            _gwentCardTypeServic = gwentCardTypeService;
            _gwentService = gwentService;
        }
        public void StartGame(GwentRoom room, bool isSpecial = false, bool isCountMMR = false)
            => _ = StartGameCore(room, isSpecial, isCountMMR);

        private async Task StartGameCore(GwentRoom room, bool isSpecial, bool isCountMMR)
        {
            try
            {
                //通知玩家游戏开始
                if (room.Player1 is ClientPlayer)
                {
                    await _hub().Clients.Client((room.Player1 as ClientPlayer).CurrentUser.ConnectionId).SendAsync("MatchResult", true);
                }
                if (room.Player2 is ClientPlayer)
                {
                    await _hub().Clients.Client((room.Player2 as ClientPlayer).CurrentUser.ConnectionId).SendAsync("MatchResult", true);
                }
                //初始化房间
                var player1 = room.Player1;
                var player2 = room.Player2;
                var isAiMatch = player1 is AIPlayer || player2 is AIPlayer;
                Action<GameResult> gameOver = result => _gwentService.InvokeGameOver(result, isAiMatch, isCountMMR);
                GwentServerGame gwentGame;
                if (player1 is ClientPlayer first && player2 is ClientPlayer second && first.CurrentUser.UserName != second.CurrentUser.UserName)
                {
                    var firstUser = first.CurrentUser;
                    var secondUser = second.CurrentUser;
                    var matchId = Guid.NewGuid().ToString("N");
                    // Register the finished human match before the result reaches either client, so the
                    // postgame GG button is authorized by a server receipt rather than by client names.
                    gameOver = result =>
                    {
                        // Use the same server id for the persisted GameResult and the GG receipt.
                        // This lets delayed GG settlement exclude its own match from prior-match checks.
                        result.Id = matchId;
                        _gwentService.RecordFinishedMatch(matchId, firstUser, secondUser, result.Time);
                        _gwentService.InvokeGameOver(result, isAiMatch, isCountMMR);
                    };
                    gwentGame = new GwentServerGame(player1, player2, _gwentCardTypeServic, gameOver, isSpecial, matchId);
                    // Rewards stay on the AI branch's fire-and-forget queue so round progression is never
                    // blocked; the queue now carries the match id and both display names for the
                    // authoritative same-opponent check performed at settlement time.
                    gwentGame.RoundWon = (winner, roundId, settledUtc) => _gwentService.QueueDailyCrown(
                        winner == 0 ? firstUser : secondUser,
                        winner == 0 ? secondUser : firstUser,
                        matchId, roundId, settledUtc);
                }
                else
                {
                    gwentGame = new GwentServerGame(player1, player2, _gwentCardTypeServic, gameOver, isSpecial);
                }
                //开始游戏改变玩家状态
                if (room.Player1 is ClientPlayer)
                {
                    (room.Player1 as ClientPlayer).CurrentUser.UserState = room.Player2 is AIPlayer ? UserState.PlayWithAI : UserState.Play;
                }
                if (room.Player2 is ClientPlayer)
                {
                    (room.Player2 as ClientPlayer).CurrentUser.UserState = room.Player1 is AIPlayer ? UserState.PlayWithAI : UserState.Play;
                }
                //开启游戏
                room.CurrentGame = gwentGame;
                await gwentGame.Play();
            }
            catch (Exception e)
            {
                // A match task failure must not leak the room or leave both users stuck in Play.
                NLog.LogManager.GetCurrentClassLogger().Error(e,
                    "Match task failed; releasing the room. Room={0}", room.RoomId);
            }
            finally
            {
                try { GameEnd(room); }
                catch (Exception error) { NLog.LogManager.GetCurrentClassLogger().Error(error, "Room cleanup failed. Room={0}", room.RoomId); }
                try { _gwentService.InovkeUserChanged(); }
                catch (Exception error) { NLog.LogManager.GetCurrentClassLogger().Warn(error, "User list notification failed after room cleanup. Room={0}", room.RoomId); }
            }
        }

        //以密码的方式进行匹配
        public void PlayerJoin(ClientPlayer player, string password)
        {
            // 两组 AI 密码分支(强制 AI / 普通密码匹配)共用:
            // 一律给 AI 套上玩家自己的套牌(五套内置套牌已下线, 见 ApplyAiDeck)。
            AIPlayer MakeAi(AIPlayer ai, int? deckIndex)
            {
                ApplyAiDeck(ai, player, deckIndex);
                return ai;
            }
            //判断是否是特殊密码
            if (password.ToLower().EndsWith("#f") || password.ToLower().EndsWith("#"))
            {
                var passwordKey = password.ToLower().Replace("#f", "").TrimEnd('#').Replace("special", "");
                // "ai@1" 里的 "@1" 指定让 AI 使用玩家账号下第 2 副套牌(0 基索引);
                // 不带 "@" 时服务端回落到玩家本次出战的套牌。
                var requestedDeckIndex = ParseRequestedDeckIndex(ref passwordKey);
                // AI 人格(ai1..ai5)暂时下线, 旧密码收敛到基础 AI。
                passwordKey = NormalizeShelvedAiKey(passwordKey);
                switch (passwordKey)
                {
                    case "ai":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(NeuralAIPlayer.CreateOrFallback(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "aild":
                    case "ldai":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(NeuralAIPlayer.CreateOrFallback(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    /*
                    // 以下五个 AI 人格(各自固定套牌)暂时下线: 旧密码已在上面统一收敛到基础 AI,
                    // 内置套牌不再使用。恢复时删掉这对注释符, 并删除 NormalizeShelvedAiKey 的收敛即可。
                    case "ai1":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new SoldierTrainAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai1ld":
                    case "ldai1":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new SoldierTrainAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai2":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new MillAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai2ld":
                    case "ldai2":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new MillAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai3":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new AuberonKingAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai3ld":
                    case "ldai3":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new AuberonKingAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai4":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new IronFalconAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai4ld":
                    case "ldai4":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new IronFalconAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai5":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new ReaverHunterAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai5ld":
                    case "ldai5":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new ReaverHunterAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    */
                    default:
                        break;
                }
            }

            foreach (var room in GwentRooms)
            {
                //如果这个房间正在等待玩家加入,并且密匙成功配对
                if (!room.IsReady && ((room.Password.ToLower() == password.ToLower() && !room.InBlacklist(player)) || (room.Password == string.Empty && password.ToLower().StartsWith("ai"))))
                {
                    room.AddPlayer(player);
                    if (room.IsReady)
                    {
                        StartGame(room, password.ToLower() == "ld", room.Password == "rank");
                        return;
                    }
                }
            }
            if (password == string.Empty)
            {
                //普通匹配(其实是以空白为密匙进行匹配)
                player.CurrentUser.UserState = UserState.Match;
            }

            else
            {
                var passwordKey = password.ToLower().Replace("#f", "").TrimEnd('#').Replace("special", "");
                // 这里同样支持 "ai@1" 的套牌引用写法。
                var requestedDeckIndex = ParseRequestedDeckIndex(ref passwordKey);
                // AI 人格(ai1..ai5)暂时下线, 旧密码收敛到基础 AI。
                passwordKey = NormalizeShelvedAiKey(passwordKey);
                switch (passwordKey)
                {
                    case "ai":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(NeuralAIPlayer.CreateOrFallback(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "aild":
                    case "ldai":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(NeuralAIPlayer.CreateOrFallback(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    /*
                    // 以下五个 AI 人格(各自固定套牌)暂时下线: 旧密码已在上面统一收敛到基础 AI,
                    // 内置套牌不再使用。恢复时删掉这对注释符, 并删除 NormalizeShelvedAiKey 的收敛即可。
                    case "ai1":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new SoldierTrainAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai1ld":
                    case "ldai1":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new SoldierTrainAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai2":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new MillAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai2ld":
                    case "ldai2":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new MillAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai3":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new AuberonKingAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai3ld":
                    case "ldai3":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new AuberonKingAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai4":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new IronFalconAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai4ld":
                    case "ldai4":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new IronFalconAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    case "ai5":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new ReaverHunterAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room);
                            return;
                        }
                    case "ai5ld":
                    case "ldai5":
                        {
                            var room = new GwentRoom(player, password);
                            room.AddPlayer(MakeAi(new ReaverHunterAI(), requestedDeckIndex));
                            GwentRooms.Add(room);
                            StartGame(room, true);
                            return;
                        }
                    */
                    default:
                        break;
                }
                //以密匙模式进行匹配
                player.CurrentUser.UserState = UserState.PasswordMatch;
            }
            GwentRooms.Add(new GwentRoom(player, password));
            return;
        }
        public async Task<bool> StopMatch(string ConnectionId)
        {   //停止匹配,如果玩家没有正在匹配,返回false
            foreach (var room in GwentRooms)
            {
                //遍历所有的房间
                //上下两个if效果等同,判断在未准备的房间中是否存在取消准备的玩家,如果有
                if (!room.IsReady && room.Player1 != null && room.Player1 is ClientPlayer && (room.Player1 as ClientPlayer).CurrentUser.ConnectionId == ConnectionId)
                {
                    //将这个玩家的状态设置为 "闲置"
                    (room.Player1 as ClientPlayer).CurrentUser.UserState = UserState.Standby;
                    //删除掉这个房间
                    GwentRooms.Remove(room);
                    //发送匹配结果,false
                    await _hub().Clients.Client((room.Player1 as ClientPlayer).CurrentUser.ConnectionId).SendAsync("MatchResult", false);
                    //将用户中的"当前玩家"设置为空
                    (room.Player1 as ClientPlayer).CurrentUser.CurrentPlayer = null;
                    //成功停止了匹配所以返回true
                    return true;
                }
                else if (!room.IsReady && room.Player2 != null && room.Player2 is ClientPlayer && (room.Player2 as ClientPlayer).CurrentUser.ConnectionId == ConnectionId)
                {
                    (room.Player2 as ClientPlayer).CurrentUser.UserState = UserState.Standby;
                    GwentRooms.Remove(room);
                    await _hub().Clients.Client((room.Player2 as ClientPlayer).CurrentUser.ConnectionId).SendAsync("MatchResult", false);
                    (room.Player2 as ClientPlayer).CurrentUser.CurrentPlayer = null;
                    return true;
                }
            }
            //没能停止匹配返回false
            return false;
        }
        public void GameEnd(GwentRoom room)
        {
            //结束游戏恢复玩家状态
            if (room.Player1 is ClientPlayer)
            {
                (room.Player1 as ClientPlayer).CurrentUser.UserState = UserState.Standby;
                (room.Player1 as ClientPlayer).CurrentUser.CurrentPlayer = null;
            }
            if (room.Player2 is ClientPlayer)
            {
                (room.Player2 as ClientPlayer).CurrentUser.UserState = UserState.Standby;
                (room.Player2 as ClientPlayer).CurrentUser.CurrentPlayer = null;
            }
            //删除房间
            GwentRooms.Remove(room);
        }
        public bool PlayerLeave(string connectionId, Exception exception = null, bool isSurrender = false)
        {   //对局中离开, 如果玩家没有正在对局,返回false
            foreach (var room in GwentRooms)
            {
                if (room.IsReady && room.Player1 is ClientPlayer && (room.Player1 as ClientPlayer).CurrentUser.ConnectionId == connectionId)
                {
                    //强制结束游戏,将获胜方设定为玩家2(待补充)
                    _ = room.CurrentGame.GameEnd(room.CurrentGame.Player2Index, exception, isSurrender);
                    return true;
                }
                if (room.IsReady && room.Player2 is ClientPlayer && (room.Player2 as ClientPlayer).CurrentUser.ConnectionId == connectionId)
                {
                    //强制结束游戏,将获胜方设定为玩家2(待补充)
                    _ = room.CurrentGame.GameEnd(room.CurrentGame.Player1Index, exception, isSurrender);
                    return true;
                }
            }
            return false;
        }
        // Find the running game of a player, with the player's index in that game
        private (GwentServerGame Game, int PlayerIndex)? FindGame(ClientPlayer player)
        {
            foreach (var room in GwentRooms.ToList())
            {
                if (!room.IsReady || room.CurrentGame == null || room.CurrentGame.IsFinished)
                    continue;
                if (room.Player1 == player)
                    return (room.CurrentGame, room.CurrentGame.Player1Index);
                if (room.Player2 == player)
                    return (room.CurrentGame, room.CurrentGame.Player2Index);
            }
            return null;
        }

        public bool IsInGame(ClientPlayer player) => FindGame(player) != null;
        public Task PlayerOperation(ClientPlayer player, User owner, Operation<UserOperationType> operation)
        {
            var found = FindGame(player);
            return found?.Game.AcceptInput(player, owner, operation) ?? Task.CompletedTask;
        }

        // The player lost the connection; the game waits for a reconnect instead of ending
        public async Task PlayerDisconnected(ClientPlayer player, int waitSeconds, User disconnectedOwner = null)
        {
            var found = FindGame(player);
            if (found == null)
                return;
            var (game, playerIndex) = found.Value;
            await game.RunGameAction(async () =>
            {
            if (game.IsFinished || (disconnectedOwner != null && player.CurrentUser != disconnectedOwner)) return;
            var enemyIndex = game.AnotherPlayer(playerIndex);
            // a locale key, translated by the client; shown without an OK button and with a timer bar
            await game.SendMessageBoxAutoClose(enemyIndex, "PopupWindow_OpponentDisconnected", waitSeconds, showTimer: true);
            if (game.Players[enemyIndex] is ClientPlayer enemy)
                await enemy.SendOperactionList();
            });
        }

        // The player is back on a new connection; send the current game state again
        public async Task<bool> PlayerReconnected(ClientPlayer player, Func<bool> claimOwnership = null)
        {
            var found = FindGame(player);
            if (found == null)
                return false;
            var (game, playerIndex) = found.Value;
            if (!await game.ResendGameState(playerIndex, claimOwnership)) return false;
            await game.RunGameAction(async () =>
            {
            if (game.IsFinished) return;
            var enemyIndex = game.AnotherPlayer(playerIndex);
            await game.SendMessageBoxAutoClose(enemyIndex, "PopupWindow_OpponentReconnected", 3);
            if (game.Players[enemyIndex] is ClientPlayer enemy)
                await enemy.SendOperactionList();
            });
            return true;
        }

        // JoinViewList
        public bool JoinViewList(User user, string roomId)
        {
            foreach (var room in GwentRooms)
            {
                if (room.RoomId == roomId && room.IsReady)
                {
                    return room.CurrentGame.JoinViewList(new Viewer(user, _hub));
                }
            }
            return false;
        }

        public bool LeaveViewList(User user, string roomId)
        {
            if (roomId == "")
            {
                foreach (var room in GwentRooms)
                {
                    if (room.IsReady && room.CurrentGame.ViewList.Any(x => x.CurrentUser.ConnectionId == user.ConnectionId))
                    {
                        return room.CurrentGame.LeaveViewList(user);
                    }
                }
                return true;
            }

            foreach (var room in GwentRooms)
            {
                if (room.RoomId == roomId && room.IsReady)
                {
                    return room.CurrentGame.LeaveViewList(user);
                }
            }
            return true;
        }

        /// <summary>
        /// 从密码键里取出可选的 "@N" 套牌序号, 并把 "@N" 从键中剥离。
        /// "ai2@1" -> 键变成 "ai2" 并返回 1; "ai2" -> 键不变, 返回 null。
        /// </summary>
        private static int? ParseRequestedDeckIndex(ref string passwordKey)
        {
            var at = passwordKey.IndexOf('@');
            if (at < 0) return null;
            var raw = passwordKey.Substring(at + 1).Trim();
            passwordKey = passwordKey.Substring(0, at).Trim();
            return int.TryParse(raw, out var index) ? index : (int?)null;
        }

        /// <summary>
        /// AI 人格(ai1..ai5 及各自的固定套牌)暂时下线: 旧密码统一收敛到基础 AI 的密码,
        /// 避免旧客户端拿着旧密码卡在"密码匹配"状态。
        /// 原映射: ai1=SoldierTrainAI(新兵训练), ai2=MillAI(阿瓦拉克),
        /// ai3=AuberonKingAI(奥贝伦王), ai4=IronFalconAI(铁隼佣兵团), ai5=ReaverHunterAI(猎龙人)。
        /// 各子类与其内置套牌代码原样保留, 恢复时把 switch 里的分支放开、并删掉这里的收敛即可。
        /// </summary>
        private static string NormalizeShelvedAiKey(string passwordKey)
        {
            switch (passwordKey)
            {
                case "ai1":
                case "ai2":
                case "ai3":
                case "ai4":
                case "ai5":
                    return "ai";
                case "ai1ld":
                case "ai2ld":
                case "ai3ld":
                case "ai4ld":
                case "ai5ld":
                case "ldai1":
                case "ldai2":
                case "ldai3":
                case "ldai4":
                case "ldai5":
                    return "aild";
                default:
                    return passwordKey;
            }
        }

        /// <summary>
        /// 给 AI 换上一副玩家自己的套牌。优先用客户端在密码里指定的序号("ai@M"),
        /// 其次是玩家本次出战的套牌(镜像对局), 再次是账号下第一副可用套牌。
        /// 五套内置套牌已下线, 只有在玩家没有任何可用套牌时才留着 AI 自带牌组兜底。
        /// </summary>
        private static void ApplyAiDeck(AIPlayer ai, ClientPlayer player, int? deckIndex)
        {
            if (ai == null) return;
            var decks = player?.CurrentUser?.Decks;
            DeckModel source = null;
            var origin = "none";
            if (deckIndex.HasValue && decks != null && deckIndex.Value >= 0 && deckIndex.Value < decks.Count)
            {
                source = decks[deckIndex.Value];
                origin = "requested index " + deckIndex.Value;
            }
            if ((source == null || source.Deck == null) && player?.Deck != null)
            {
                source = player.Deck;
                origin = "the player's match deck";
            }
            if (source == null && decks != null)
            {
                source = decks.FirstOrDefault(x => x != null && !string.IsNullOrEmpty(x.Leader));
                origin = "the first saved deck";
            }
            if (source == null || source.Deck == null || string.IsNullOrEmpty(source.Leader))
            {
                NLog.LogManager.GetCurrentClassLogger().Warn(
                    "AI deck override skipped: the player has no usable deck, keeping the built-in AI deck.");
                return;
            }
            // 用副本而不是引用: 对局中抽牌/弃牌都会改列表, 不能让它回流到玩家存档或
            // 玩家自己那份出战套牌。玩家出战套牌在 Match() 里已经过 CardInventory 校验,
            // 这里连 PremiumCards 一起拷过来即可。
            ai.Deck = new DeckModel
            {
                Id = source.Id,
                Name = source.Name,
                Leader = source.Leader,
                Deck = source.Deck.ToList(),
                PremiumCards = source.PremiumCards == null
                    ? null : new Dictionary<string, int>(source.PremiumCards),
                PremiumLeader = source.PremiumLeader,
            };
            NLog.LogManager.GetCurrentClassLogger().Info(
                "AI {0} plays '{1}' ({2} cards, deck source: {3}).",
                ai.PlayerName, ai.Deck.Name, ai.Deck.Deck.Count, origin);
        }
    }
}
