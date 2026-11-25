using System;
using System.Collections.Generic;
using Assets.Script.Localization;
using Cynthia.Card;
using UnityEngine;
using UnityEngine.UI;

// A compact casual-match picker built solely from the extracted old-client
// GwentButton prefab. Selecting a row starts its forced AI match immediately.
// The trigger is anchored under the whole card/password panel (CardShow in
// Game.unity) and the opponent list still unfolds upwards from it.
//
// The picker also exposes which deck the AI should play. The five built-in AI
// decks (ai1..ai5) are retired: the bottom row is a drop-down that lists the
// decks saved on the player's own account, defaulting to the deck the player
// brought to this match (mirror match). The selection is carried to the server
// in the match password as "ai@<deckIndex>", which GwentMatchs.PlayerJoin
// parses before it builds the AIPlayer.
public sealed class AiQuickMatchSelector : MonoBehaviour
{
    public sealed class Opponent
    {
        public readonly int Index;
        public readonly string Password;
        public readonly string NameKey;

        public Opponent(int index, string password, string nameKey)
        {
            Index = index;
            Password = password;
            NameKey = nameKey;
        }
    }

    // Only the generic AI is offered for now. The former ai1..ai5 entries are
    // shelved together with their built-in decks (SoldierTrainAI / MillAI /
    // AuberonKingAI / IronFalconAI / ReaverHunterAI) until the new AI design is
    // decided; add them back here, and restore the matching server branches in
    // GwentMatchs.NormalizeShelvedAiKey, to bring the personalities back.
    public static readonly IList<Opponent> Opponents = new List<Opponent>
    {
        new Opponent(0, "ai", "ai0_name"),
    };

    private const string LegacyButtonPrefab = "Prefab/GwentButton";
    private const float TriggerHeight = 46f;
    private const float RowHeight = 42f;
    // The trigger hangs from the bottom edge of the whole card/password panel.
    private const float PanelGap = 12f;
    private const float PopupGap = 4f;
    // No deck can be resolved yet (no saved decks, or the roster is still loading).
    private const int NoDeck = -1;
    private const int MaxDeckLabelChars = 14;

    private MatchInfo owner;
    private GameObject root;
    private GameObject popup;
    private GameObject deckPopup;
    private Text triggerLabel;
    private Text deckLabel;
    private readonly List<Row> rows = new List<Row>();
    private readonly List<DeckRow> deckRows = new List<DeckRow>();
    private int selectedDeck = NoDeck;
    // The battle deck the current selection was synced from, so that a deliberate
    // pick inside the panel survives re-opening unless the battle deck changes.
    private string syncedBattleDeckId;

    private sealed class Row { public Opponent Opponent; public Text Label; }
    private sealed class DeckRow { public int DeckIndex; public Text Label; public GameObject Root; }

    public static AiQuickMatchSelector Attach(MatchInfo matchInfo)
    {
        if (matchInfo == null || matchInfo.MatchUI == null) return null;
        var selector = matchInfo.MatchUI.GetComponent<AiQuickMatchSelector>();
        if (selector == null) selector = matchInfo.MatchUI.AddComponent<AiQuickMatchSelector>();
        selector.Initialize(matchInfo);
        return selector;
    }

    private void Initialize(MatchInfo matchInfo)
    {
        if (owner != null) return;
        owner = matchInfo;
        var prefab = Resources.Load<GameObject>(LegacyButtonPrefab);
        var passwordRect = owner.MatchPasswordObject == null ? null : owner.MatchPasswordObject.GetComponent<RectTransform>();
        // In Game.unity the casual-match password lives directly inside the framed
        // CardShow panel (anchored centre, 419x851). Taking the bounds from that
        // parent keeps the trigger under the real panel instead of at a fixed
        // offset above the password box.
        var panelRect = passwordRect == null ? null : passwordRect.parent as RectTransform;
        if (prefab == null || panelRect == null)
        {
            Debug.LogError("AI quick match requires Prefab/GwentButton and the casual-match password field.");
            enabled = false;
            return;
        }

        var panelWidth = panelRect.rect.width;
        if (panelWidth <= 0f && passwordRect != null) panelWidth = passwordRect.rect.width;

        root = new GameObject("AiQuickMatch", typeof(RectTransform));
        root.layer = owner.MatchPasswordObject.layer;
        var rootRect = root.GetComponent<RectTransform>();
        rootRect.SetParent(panelRect, false);
        // Anchor to the panel's bottom edge and pivot at the top, so the trigger
        // always hangs just below the panel and can never cover the password box.
        // Equal left/right insets make it span the panel's full width.
        rootRect.anchorMin = rootRect.anchorMax = new Vector2(.5f, 0f);
        rootRect.pivot = new Vector2(.5f, 1f);
        rootRect.sizeDelta = new Vector2(panelWidth, TriggerHeight);
        rootRect.anchoredPosition = new Vector2(0f, -PanelGap);
        root.transform.SetAsLastSibling();

        var trigger = MakeLegacyButton(prefab, root.transform, "AiQuickMatchTrigger", Vector2.zero, TriggerHeight, panelWidth);
        triggerLabel = trigger.GetComponentInChildren<Text>();
        trigger.GetComponent<Button>().onClick.AddListener(Toggle);

        // Row 0 holds the deck drop-down, rows 1..N hold the opponents.
        var totalRows = Opponents.Count + 1;
        popup = new GameObject("AiQuickMatchPopup", typeof(RectTransform));
        popup.layer = root.layer;
        var popupRect = popup.GetComponent<RectTransform>();
        popupRect.SetParent(root.transform, false);
        popupRect.anchorMin = popupRect.anchorMax = new Vector2(.5f, 0f);
        popupRect.pivot = new Vector2(.5f, 0f);
        popupRect.sizeDelta = new Vector2(panelWidth, totalRows * RowHeight);
        // Rows keep unfolding upwards, exactly as they did before the move.
        popupRect.anchoredPosition = new Vector2(0f, TriggerHeight + PopupGap);

        var deckButton = MakeLegacyButton(prefab, popup.transform, "AiQuickMatchDeck",
            new Vector2(0f, 0f), RowHeight, panelWidth);
        deckLabel = deckButton.GetComponentInChildren<Text>();
        deckButton.GetComponent<Button>().onClick.AddListener(ToggleDeckMenu);

        foreach (var opponent in Opponents)
        {
            var current = opponent;
            var button = MakeLegacyButton(prefab, popup.transform, "AiQuickMatch-" + current.Index,
                new Vector2(0f, (current.Index + 1) * RowHeight), RowHeight, panelWidth);
            var label = button.GetComponentInChildren<Text>();
            rows.Add(new Row { Opponent = current, Label = label });
            button.GetComponent<Button>().onClick.AddListener(() => StartOpponent(current));
        }

        // The deck list unfolds upwards from the deck row and covers the opponent
        // rows while it is open; picking an entry closes it again.
        deckPopup = new GameObject("AiQuickMatchDeckPopup", typeof(RectTransform));
        deckPopup.layer = root.layer;
        var deckPopupRect = deckPopup.GetComponent<RectTransform>();
        deckPopupRect.SetParent(popup.transform, false);
        deckPopupRect.anchorMin = deckPopupRect.anchorMax = new Vector2(.5f, 0f);
        deckPopupRect.pivot = new Vector2(.5f, 0f);
        deckPopupRect.sizeDelta = new Vector2(panelWidth, RowHeight);
        deckPopupRect.anchoredPosition = new Vector2(0f, RowHeight + PopupGap);

        popup.SetActive(false);
        deckPopup.SetActive(false);
        RefreshDeckOptions();
        RefreshLabels();
    }

    private static GameObject MakeLegacyButton(GameObject prefab, Transform parent, string name, Vector2 position, float height, float width)
    {
        var button = Instantiate(prefab, parent, false);
        button.name = name;
        var rect = button.GetComponent<RectTransform>();
        rect.anchorMin = rect.anchorMax = new Vector2(.5f, 0f);
        rect.pivot = new Vector2(.5f, 0f);
        rect.anchoredPosition = position;
        rect.sizeDelta = new Vector2(width, height);
        return button;
    }

    public void SetVisible(bool visible)
    {
        if (root == null) return;
        if (!visible) Close();
        root.SetActive(visible);
    }

    public void Close()
    {
        if (popup != null) popup.SetActive(false);
        if (deckPopup != null) deckPopup.SetActive(false);
    }

    private void Toggle()
    {
        if (owner == null || owner.IsRankMatch || owner.IsDoingMatch || popup == null) return;
        var open = !popup.activeSelf;
        if (open) RefreshDeckOptions();
        popup.SetActive(open);
        if (!open && deckPopup != null) deckPopup.SetActive(false);
    }

    private void ToggleDeckMenu()
    {
        if (owner == null || owner.IsRankMatch || owner.IsDoingMatch || deckPopup == null) return;
        var open = !deckPopup.activeSelf;
        if (open) RefreshDeckOptions();
        deckPopup.SetActive(open);
    }

    private IList<DeckModel> Decks { get { return owner == null ? null : owner.SavedDecks; } }

    // The drop-down follows the deck the player is bringing to this match, so the
    // default is a mirror match. A pick made inside the panel is kept until the
    // battle deck itself changes or the saved decks no longer cover the index.
    private void SyncToBattleDeck()
    {
        var decks = Decks;
        if (decks == null || decks.Count == 0)
        {
            selectedDeck = NoDeck;
            syncedBattleDeckId = null;
            return;
        }
        var battleDeckId = owner == null ? null : owner.CurrentDeckId;
        var battleDeckChanged = !string.Equals(syncedBattleDeckId, battleDeckId, StringComparison.Ordinal);
        if (battleDeckChanged || selectedDeck < 0 || selectedDeck >= decks.Count)
        {
            syncedBattleDeckId = battleDeckId;
            selectedDeck = IndexOfDeck(decks, battleDeckId);
        }
    }

    private static int IndexOfDeck(IList<DeckModel> decks, string deckId)
    {
        if (decks != null && !string.IsNullOrEmpty(deckId))
            for (var index = 0; index < decks.Count; index++)
                if (decks[index] != null && decks[index].Id == deckId) return index;
        return 0;
    }

    private int EffectiveDeckIndex()
    {
        var decks = Decks;
        if (decks == null || decks.Count == 0) return NoDeck;
        if (selectedDeck >= 0 && selectedDeck < decks.Count) return selectedDeck;
        return IndexOfDeck(decks, owner == null ? null : owner.CurrentDeckId);
    }

    // Rebuilds the drop-down entries from the player's saved decks. Also clamps a
    // stale selection after decks are deleted or renamed in the deck editor.
    private void RefreshDeckOptions()
    {
        if (deckPopup == null) return;
        foreach (var row in deckRows)
            if (row.Root != null) Destroy(row.Root);
        deckRows.Clear();

        var prefab = Resources.Load<GameObject>(LegacyButtonPrefab);
        if (prefab == null) return;

        SyncToBattleDeck();

        var decks = Decks;
        var count = decks == null ? 0 : decks.Count;
        var rect = deckPopup.GetComponent<RectTransform>();
        var width = rect.sizeDelta.x;
        rect.sizeDelta = new Vector2(width, Mathf.Max(1, count) * RowHeight);

        if (count == 0)
        {
            // The match menu itself refuses to open without a deck, so this is only
            // a transient state while the deck roster is still loading.
            var placeholder = MakeLegacyButton(prefab, deckPopup.transform, "AiQuickMatchDeck-none",
                Vector2.zero, RowHeight, width);
            deckRows.Add(new DeckRow { DeckIndex = NoDeck, Label = placeholder.GetComponentInChildren<Text>(), Root = placeholder });
            RefreshDeckLabels();
            return;
        }

        for (var deckIndex = 0; deckIndex < count; deckIndex++)
        {
            var button = MakeLegacyButton(prefab, deckPopup.transform, "AiQuickMatchDeck-" + deckIndex,
                new Vector2(0f, deckIndex * RowHeight), RowHeight, width);
            var label = button.GetComponentInChildren<Text>();
            var current = deckIndex;
            deckRows.Add(new DeckRow { DeckIndex = deckIndex, Label = label, Root = button });
            button.GetComponent<Button>().onClick.AddListener(() => SelectDeck(current));
        }
        RefreshDeckLabels();
    }

    private void SelectDeck(int deckIndex)
    {
        if (deckIndex < 0) return;
        selectedDeck = deckIndex;
        if (deckPopup != null) deckPopup.SetActive(false);
        RefreshLabels();
    }

    private void StartOpponent(Opponent opponent)
    {
        if (owner == null || owner.IsRankMatch || owner.IsDoingMatch) return;
        Close();
        owner.StartAiQuickMatch(BuildPassword(opponent), forceAi: true);
    }

    // "ai@1" asks the server to build the AI from the player's second saved deck.
    // Without a resolvable deck the bare "ai" password is sent and the server falls
    // back to the deck the player brought to the match. ForcedAiPassword appends "#f".
    private string BuildPassword(Opponent opponent)
    {
        var deckIndex = EffectiveDeckIndex();
        return deckIndex < 0 ? opponent.Password : opponent.Password + "@" + deckIndex.ToString();
    }

    private string CurrentDeckName()
    {
        var decks = Decks;
        var deckIndex = EffectiveDeckIndex();
        if (decks == null || deckIndex < 0 || deckIndex >= decks.Count) return LocalizedLabel.Get("AiMatch_NoDeck");
        var name = decks[deckIndex] == null ? null : decks[deckIndex].Name;
        if (string.IsNullOrEmpty(name)) return LocalizedLabel.Get("AiMatch_NoDeck");
        name = name.Trim();
        if (name.Length > MaxDeckLabelChars) name = name.Substring(0, MaxDeckLabelChars) + "…";
        return name;
    }

    private void OnEnable() { TextLocalization.LanguageChanged += RefreshLabels; RefreshLabels(); }
    private void OnDisable() { TextLocalization.LanguageChanged -= RefreshLabels; }

    private void RefreshLabels()
    {
        // The trigger owns its own label key; MainMenu_PlayingvsAIText stays reserved
        // for the online-count HUD statistic.
        if (triggerLabel != null) triggerLabel.text = LocalizedLabel.Get("MainMenu_PlayVsAIButton");
        if (deckLabel != null) deckLabel.text = LocalizedLabel.Get("AiMatch_DeckLabel", CurrentDeckName());
        foreach (var row in rows)
            if (row.Label != null)
                row.Label.text = LocalizedLabel.Get("AiMatch_OpponentLabel", LocalizedLabel.Get(row.Opponent.NameKey));
        RefreshDeckLabels();
    }

    private void RefreshDeckLabels()
    {
        var decks = Decks;
        var selected = EffectiveDeckIndex();
        foreach (var row in deckRows)
        {
            if (row.Label == null) continue;
            string name;
            if (row.DeckIndex < 0) name = LocalizedLabel.Get("AiMatch_NoDeck");
            else if (decks != null && row.DeckIndex < decks.Count && decks[row.DeckIndex] != null) name = decks[row.DeckIndex].Name;
            else name = LocalizedLabel.Get("AiMatch_NoDeck");
            var mark = row.DeckIndex >= 0 && row.DeckIndex == selected ? "▶ " : "";
            row.Label.text = mark + name;
        }
    }
}
