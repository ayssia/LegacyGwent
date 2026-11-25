using Assets.Script.Localization;
using Autofac;
using Cynthia.Card.Client;
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

public class LoginClick : MonoBehaviour
{
    private static bool IsLogining = false;

    public InputField Username;
    public InputField Password;
    public Text LogMessage;
    public Toggle RecordStatus;

    private GwentClientService _client;
    private LocalizationService _translator;
    private GameObject[] _formParts;
    private bool _autoLoginRunning;

    /// <summary>自动登录是否正在进行（供外部避免重复触发）。</summary>
    public bool IsAutoLoginRunning => _autoLoginRunning;

    private void Start()
    {
        void IsOnPreservation(bool isOn)
        {
            if (isOn)
            {
                PlayerPrefs.SetString("Username", Username.text);
                PlayerPrefs.SetString("Password", Password.text);
            }
        }
        RecordStatus.isOn = PlayerPrefs.GetInt("RecordBox", 0) != 0;
        if (RecordStatus.isOn)
        {
            Username.text = PlayerPrefs.GetString("Username", "");
            Password.text = PlayerPrefs.GetString("Password", "");
        }
        RecordStatus.onValueChanged.AddListener(x =>
        {
            PlayerPrefs.SetInt("RecordBox", x ? 1 : 0);
            IsOnPreservation(x);
        });
        Username.onValueChanged.AddListener(x =>
        {
            IsOnPreservation(RecordStatus.isOn);
        });
        Password.onValueChanged.AddListener(x =>
        {
            IsOnPreservation(RecordStatus.isOn);
        });

        EnsureServices();
        CacheFormParts();
    }

    private void EnsureServices()
    {
        if (_client == null)
            _client = DependencyResolver.Container.Resolve<GwentClientService>();
        if (_translator == null)
            _translator = DependencyResolver.Container.Resolve<LocalizationService>();
    }

    /// <summary>缓存登录表单的子对象（保留登录提示文本，用于显示自动登录状态）。</summary>
    private void CacheFormParts()
    {
        if (_formParts != null) return;
        var parts = new List<GameObject>();
        foreach (Transform child in transform)
        {
            if (child == null) continue;
            if (LogMessage != null && child.gameObject == LogMessage.gameObject) continue;
            parts.Add(child.gameObject);
        }
        _formParts = parts.ToArray();
    }

    /// <summary>显示/隐藏账号密码输入区（登录提示文本始终保留）。</summary>
    public void SetLoginFormVisible(bool visible)
    {
        CacheFormParts();
        if (_formParts == null) return;
        foreach (var part in _formParts)
        {
            if (part != null) part.SetActive(visible);
        }
    }

    /// <summary>
    /// 本地服务器自动登录入口：由 GameInit 在探测到服务器端口可连接后调用。
    /// 没有可复用凭据时不做任何处理，保持手动登录界面。
    /// </summary>
    public async void TryAutoLogin()
    {
        if (IsLogining || _autoLoginRunning) return;
        EnsureServices();

        var credentials = AutoLoginSettings.LoadCredentials();
        if (credentials == null)
        {
            Debug.Log("[LegacyGwent] 自动登录: 没有可用凭据, 保留登录界面");
            return;
        }

        _autoLoginRunning = true;
        SetLoginFormVisible(false);
        if (LogMessage != null) LogMessage.text = _translator.GetText("LoginMenu_AutoLogging");
        Debug.Log("[LegacyGwent] 自动登录: 开始 (凭据来源=" + credentials.Source + ")");

        var success = false;
        try
        {
            success = await DoLoginAsync(credentials.Username, credentials.Password, true);
        }
        catch (Exception e)
        {
            Debug.LogError("[LegacyGwent] 自动登录异常: " + e.GetBaseException().GetType().Name);
        }

        _autoLoginRunning = false;
        if (success || this == null) return;

        // 自动登录失败时恢复表单，让用户手动处理（例如密码已变更）
        SetLoginFormVisible(true);
        if (LogMessage != null)
            LogMessage.text = _translator.GetText("LoginMenu_AutoLoginFailed") + "\n" + LogMessage.text;
    }

    public async void Login()
    {
        if (IsLogining) return;
        EnsureServices();
        await DoLoginAsync(Username.text, Password.text, false);
    }

    /// <summary>登录主流程（手动/自动共用）。返回是否已成功登录并开始切换场景。</summary>
    private async Task<bool> DoLoginAsync(string username, string password, bool autoLogin)
    {
        if (IsLogining)
            Debug.Log("因为是true,所以登陆请求被本地拦截");
        if (IsLogining) return false;
        IsLogining = true;
        if (LogMessage != null)
            LogMessage.text = _translator.GetText(autoLogin ? "LoginMenu_AutoLogging" : "LoginMenu_LoggingIn");
        var loginStage = "connect";
        try
        {
            await _client.EnsureConnectedAsync();
            loginStage = "authenticate";
            Debug.Log("[LegacyGwent] Login: requesting authentication; connection=" + _client.HubConnection.State);
            await _client.Login(username, password);
            if (_client.User == null)
            {
                Debug.LogWarning("[LegacyGwent] Login: server rejected credentials.");
                if (LogMessage != null) LogMessage.text = _translator.GetText("LoginMenu_WrongCredentials");
                return false;
            }
            //Debug.Log($"用户名是:{_client.User.UserName},密码是:{_client.User.PassWord}");

            // 记住凭据, 下次检测到本地服务器时直接登录
            AutoLoginSettings.SaveCredentials(username, password);

            loginStage = "load-game";
            Debug.Log("[LegacyGwent] Login: authenticated; loading Game scene.");
            if (LogMessage != null)
                LogMessage.text = string.Format(_translator.GetText("LoginMenu_WelcomeMessage"), _client.User.PlayerName);

            //如果有未完成的对局,直接回到对局中
            if (await _client.Reconnect())
            {
                _client.ClientState = ClientState.Play;
                ClientGlobalInfo.IsReconnecting = true;
                SceneManager.LoadScene("GamePlay");
                return true;
            }

            //SceneManager.LoadScene("Game");

            AsyncOperation asyncLoad = SceneManager.LoadSceneAsync("Game");
            asyncLoad.completed += (AsyncOperation op) => {
                _client.ClientState = ClientState.Standby;
                // Debug.Log("执行了!跳转后");
                IsLogining = false;
            };

            return true;
            // Debug.Log("执行了!跳转后");
        }
        catch (System.Exception exception)
        {
            // Record only types and phase: server exception messages may contain account data.
            var failure = exception.GetBaseException();
            var failureCode = loginStage + "/" + failure.GetType().Name;
            Debug.LogError("[LegacyGwent] Login failed: " + failureCode);
            if (failure is System.ExecutionEngineException aotError)
                Debug.LogError("[LegacyGwent] AOT failure: " + aotError.Message);
            if (LogMessage != null)
            {
                var message = _translator.GetText(autoLogin ? "LoginMenu_AutoLoginFailed" : "LoginMenu_LoginError");
                LogMessage.text = message + "\n[" + failureCode + "]";
            }
            return false;
        }
        finally
        {
            // Debug.Log("执行了!finally");
            IsLogining = false;
        }
    }

    public void Clean()
    {
        Username.text = "";
        Password.text = "";
        LogMessage.text = "";
    }
    
}
