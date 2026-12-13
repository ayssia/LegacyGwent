using System;
using System.Collections.Generic;
using Assets.Script.Localization;
using Cynthia.Card;
using UnityEngine;
using UnityEngine.UI;

// Direct AI deck picker anchored below the CardShow panel in Casual Match.
// Since there is only a single Neural AI opponent, the legacy "choose AI opponent"
// menu and password box are removed: pick the AI's deck directly here (defaults to
// mirror match with the player's current battle deck) and click "开始对局" to start.
public sealed class AiQuickMatchSelector : MonoBehaviour
{
    private const string DefaultAiPassword = "ai";
    private const string LegacyButtonPrefab = "Prefab/GwentButton";
    private const float TriggerHeight = 46f;
    private const float RowHeight = 42f;
    private const float PanelGap = 12f;
    private const float PopupGap = 4f;
    private const int MaxVisibleDeckRows = 8;
    private const int NoDeck = -1;
    private const int MaxDeckLabelChars = 14;

    private MatchInfo owner;
    private GameObject root;
    private GameObject deckPopup;
    private RectTransform deckContent;
    private ScrollRect deckScrollRect;
    private Text deckLabel;
    private readonly List<DeckRow> deckRows = new List<DeckRow>();
    private int selectedDeck = NoDeck;
    // The battle deck the current selection was synced from, so a deliberate pick
    // survives closing/re-opening the dropdown unless the player changes their own deck.
    private string syncedBattleDeckId;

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
        // CardShow panel (anchored centre, 419x851) is the parent of MatchPasswordObject even when hidden.
        var panelRect = passwordRect == null ? null : passwordRect.parent as RectTransform;
        if (prefab == null || panelRect == null)
        {
            Debug.LogError("AI deck selector requires Prefab/GwentButton and the CardShow panel.");
            enabled = false;
            return;
        }

        var panelWidth = panelRect.rect.width;
        if (panelWidth <= 0f && passwordRect != null) panelWidth = passwordRect.rect.width;
        if (panelWidth <= 0f) panelWidth = 419f;

        root = new GameObject("AiQuickMatch", typeof(RectTransform));
        root.layer = owner.MatchPasswordObject.layer;
        var rootRect = root.GetComponent<RectTransform>();
        rootRect.SetParent(panelRect, false);
        rootRect.anchorMin = rootRect.anchorMax = new Vector2(.5f, 0f);
        rootRect.pivot = new Vector2(.5f, 1f);
        rootRect.sizeDelta = new Vector2(panelWidth, TriggerHeight);
        rootRect.anchoredPosition = new Vector2(0f, -PanelGap);
        root.transform.SetAsLastSibling();

        // Single direct AI deck selector button: clicking immediately toggles the deck list.
        var deckButton = MakeLegacyButton(prefab, root.transform, "AiQuickMatchDeck", Vector2.zero, TriggerHeight, panelWidth, anchorTop: false);
        deckLabel = deckButton.GetComponentInChildren<Text>();
        deckButton.GetComponent<Button>().onClick.AddListener(ToggleDeckMenu);

        // Scrollable deck list unfolding upwards above the AI deck button (never overflows screen with 20+ decks).
        deckPopup = new GameObject("AiQuickMatchDeckPopup", typeof(RectTransform), typeof(Image), typeof(RectMask2D), typeof(ScrollRect));
        deckPopup.layer = root.layer;
        var deckPopupRect = deckPopup.GetComponent<RectTransform>();
        deckPopupRect.SetParent(root.transform, false);
        deckPopupRect.anchorMin = deckPopupRect.anchorMax = new Vector2(.5f, 0f);
        deckPopupRect.pivot = new Vector2(.5f, 0f);
        deckPopupRect.sizeDelta = new Vector2(panelWidth, RowHeight);
        deckPopupRect.anchoredPosition = new Vector2(0f, TriggerHeight + PopupGap);

        var bg = deckPopup.GetComponent<Image>();
        bg.color = new Color(0.05f, 0.05f, 0.07f, 0.92f);

        var contentObj = new GameObject("Content", typeof(RectTransform));
        contentObj.layer = root.layer;
        deckContent = contentObj.GetComponent<RectTransform>();
        deckContent.SetParent(deckPopupRect, false);
        deckContent.anchorMin = deckContent.anchorMax = new Vector2(.5f, 1f);
        deckContent.pivot = new Vector2(.5f, 1f);
        deckContent.anchoredPosition = Vector2.zero;
        deckContent.sizeDelta = new Vector2(panelWidth, RowHeight);

        deckScrollRect = deckPopup.GetComponent<ScrollRect>();
        deckScrollRect.content = deckContent;
        deckScrollRect.viewport = deckPopupRect;
        deckScrollRect.horizontal = false;
        deckScrollRect.vertical = true;
        deckScrollRect.movementType = ScrollRect.MovementType.Clamped;
        deckScrollRect.scrollSensitivity = 32f;

        deckPopup.SetActive(false);
        RefreshDeckOptions();
        RefreshLabels();
    }

    private static GameObject MakeLegacyButton(GameObject prefab, Transform parent, string name, Vector2 position, float height, float width, bool anchorTop)
    {
        var button = Instantiate(prefab, parent, false);
        button.name = name;
        var rect = button.GetComponent<RectTransform>();
        var yAnchor = anchorTop ? 1f : 0f;
        rect.anchorMin = rect.anchorMax = new Vector2(.5f, yAnchor);
        rect.pivot = new Vector2(.5f, yAnchor);
        rect.anchoredPosition = position;
        rect.sizeDelta = new Vector2(width, height);
        return button;
    }

    public void SetVisible(bool visible)
    {
        if (root == null) return;
        if (!visible) Close();
        root.SetActive(visible);
        if (visible) SyncSelection();
    }

    public void Close()
    {
        if (deckPopup != null) deckPopup.SetActive(false);
        RefreshLabels();
    }

    public void SyncSelection()
    {
        SyncToBattleDeck();
        RefreshLabels();
    }

    /// <summary>Builds the server match key ("ai@<deckIndex>") for the currently chosen AI deck.</summary>
    public string BuildSelectedPassword()
    {
        SyncToBattleDeck();
        var deckIndex = EffectiveDeckIndex();
        return deckIndex < 0 ? DefaultAiPassword : DefaultAiPassword + "@" + deckIndex.ToString();
    }

    private void ToggleDeckMenu()
    {
        if (owner == null || owner.IsRankMatch || owner.IsDoingMatch || deckPopup == null) return;
        var open = !deckPopup.activeSelf;
        if (open)
        {
            RefreshDeckOptions();
            root.transform.SetAsLastSibling();
        }
        deckPopup.SetActive(open);
        if (open && deckScrollRect != null)
        {
            // Scroll so the currently selected deck is cleanly visible.
            var count = deckRows.Count;
            if (count > MaxVisibleDeckRows)
            {
                var idx = Mathf.Clamp(EffectiveDeckIndex(), 0, count - 1);
                var norm = 1f - (idx / (float)Mathf.Max(1, count - 1));
                deckScrollRect.verticalNormalizedPosition = Mathf.Clamp01(norm);
            }
            else
            {
                deckScrollRect.verticalNormalizedPosition = 1f;
            }
        }
        RefreshLabels();
    }

    private IList<DeckModel> Decks { get { return owner == null ? null : owner.SavedDecks; } }

    // Defaults to mirror match with the player's current battle deck; keeps a deliberate pick
    // until the player switches their own battle deck or saved decks shrink.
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

    public void RefreshDeckOptions()
    {
        if (deckPopup == null || deckContent == null) return;
        foreach (var row in deckRows)
            if (row.Root != null) Destroy(row.Root);
        deckRows.Clear();

        var prefab = Resources.Load<GameObject>(LegacyButtonPrefab);
        if (prefab == null) return;

        SyncToBattleDeck();

        var decks = Decks;
        var count = decks == null ? 0 : decks.Count;
        var popupRect = deckPopup.GetComponent<RectTransform>();
        var width = popupRect.sizeDelta.x;
        var visibleRows = Mathf.Clamp(Mathf.Max(1, count), 1, MaxVisibleDeckRows);
        popupRect.sizeDelta = new Vector2(width, visibleRows * RowHeight);
        deckContent.sizeDelta = new Vector2(width, Mathf.Max(1, count) * RowHeight);
        deckContent.anchoredPosition = Vector2.zero;

        if (count == 0)
        {
            var placeholder = MakeLegacyButton(prefab, deckContent, "AiQuickMatchDeck-none",
                Vector2.zero, RowHeight, width, anchorTop: true);
            deckRows.Add(new DeckRow { DeckIndex = NoDeck, Label = placeholder.GetComponentInChildren<Text>(), Root = placeholder });
            RefreshDeckLabels();
            return;
        }

        for (var deckIndex = 0; deckIndex < count; deckIndex++)
        {
            var button = MakeLegacyButton(prefab, deckContent, "AiQuickMatchDeck-" + deckIndex,
                new Vector2(0f, -deckIndex * RowHeight), RowHeight, width, anchorTop: true);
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
        if (deckLabel != null)
        {
            var arrow = (deckPopup != null && deckPopup.activeSelf) ? " ▼" : " ▲";
            deckLabel.text = LocalizedLabel.Get("AiMatch_DeckLabel", CurrentDeckName()) + arrow;
        }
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
