using System;
using System.IO;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;

// Offline acceptance checks for the AI quick-match catalogue and its language packs.
public static class AiQuickMatchVerification
{
    private static readonly string[] Languages = { "cn", "en", "pl", "ru" };

    [MenuItem("Tools/Legacy Gwent/Verify/AI Quick Match")]
    public static void Run()
    {
        Require(Resources.Load<GameObject>("Prefab/GwentButton") != null,
            "AI quick match must use the extracted old-client GwentButton prefab.");
        Require(MatchInfo.ForcedAiPassword("ai") == "ai#f",
            "Default AI does not route to its forced-match password.");
        Require(MatchInfo.ForcedAiPassword("ai@0") == "ai@0#f",
            "Deck-selected AI does not route to its forced-match password.");

        foreach (var language in Languages)
        {
            VerifyPack(Resources.Load<TextAsset>("Locales/" + language).text, language + " bundled");
            var streaming = Path.Combine(Application.dataPath, "StreamingFile", "Locales", language + ".json");
            VerifyPack(File.ReadAllText(streaming), language + " streaming");
        }
        Debug.Log("AI quick-match verification passed: direct AI deck selector, legacy button prefab, and localized labels.");
    }

    private static void VerifyPack(string text, string source)
    {
        var menu = (JObject)JObject.Parse(text.TrimStart('\uFEFF'))["MenuLocales"];
        Require(menu != null && !string.IsNullOrWhiteSpace((string)menu["AiMatch_DeckLabel"]),
            source + " is missing the AI deck selector label.");
        Require(!string.IsNullOrWhiteSpace((string)menu["MatchmakingMenu_PlayButton"]),
            source + " is missing the start-match button label.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
