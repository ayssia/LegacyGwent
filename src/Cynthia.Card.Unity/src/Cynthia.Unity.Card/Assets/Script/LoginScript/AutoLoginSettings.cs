using System;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;

/// <summary>
/// 本地服务器自动登录：配置读取、凭据存取、服务器端口探测。
///
/// 凭据来源优先级（高 -> 低）：
///   1. 环境变量 GWENT_AUTO_USER / GWENT_AUTO_PASS
///   2. 客户端 exe 同目录下的 AutoLogin.txt（首个非空非注释行为账号，第二行为密码）
///   3. 上次登录成功后自动保存的凭据（PlayerPrefs，Base64 混淆存储）
///
/// 开关（环境变量 GWENT_AUTO_LOGIN）：
///   0 / false / off  关闭自动登录
///   always / any     即使服务器不是本机也尝试自动登录
///   未设置            仅在服务器为本地回环地址时自动登录
/// </summary>
public static class AutoLoginSettings
{
    private const string UserPrefsKey = "AutoLogin_Username";
    private const string PassPrefsKey = "AutoLogin_Password";
    private const string CredentialFileName = "AutoLogin.txt";
    private const string Base64Prefix = "b64:";

    public sealed class Credentials
    {
        public string Username;
        public string Password;
        public string Source;
    }

    /// <summary>自动登录总开关。</summary>
    public static bool Enabled
    {
        get
        {
            var value = ReadEnvironment("GWENT_AUTO_LOGIN");
            if (string.IsNullOrEmpty(value)) return true;
            value = value.Trim().ToLowerInvariant();
            return !(value == "0" || value == "false" || value == "off" || value == "no");
        }
    }

    /// <summary>是否允许对非本地服务器自动登录（默认只对本地服务器生效）。</summary>
    public static bool AllowRemoteServer
    {
        get
        {
            var value = ReadEnvironment("GWENT_AUTO_LOGIN");
            if (string.IsNullOrEmpty(value)) return false;
            value = value.Trim().ToLowerInvariant();
            return value == "always" || value == "any" || value == "all";
        }
    }

    /// <summary>按优先级读取可复用的登录凭据；没有则返回 null（此时保留手动登录界面）。</summary>
    public static Credentials LoadCredentials()
    {
        var user = ReadEnvironment("GWENT_AUTO_USER");
        var pass = ReadEnvironment("GWENT_AUTO_PASS");
        if (!string.IsNullOrEmpty(user) && pass != null)
        {
            return new Credentials { Username = user, Password = pass, Source = "environment" };
        }

        var fromFile = LoadCredentialsFromFile();
        if (fromFile != null) return fromFile;

        var savedUser = Decode(PlayerPrefs.GetString(UserPrefsKey, ""));
        var savedPass = Decode(PlayerPrefs.GetString(PassPrefsKey, ""));
        if (!string.IsNullOrEmpty(savedUser))
        {
            return new Credentials { Username = savedUser, Password = savedPass, Source = "player-prefs" };
        }
        return null;
    }

    /// <summary>登录成功后调用，记住凭据以便下次自动登录。</summary>
    public static void SaveCredentials(string username, string password)
    {
        if (string.IsNullOrEmpty(username)) return;
        try
        {
            PlayerPrefs.SetString(UserPrefsKey, Encode(username));
            PlayerPrefs.SetString(PassPrefsKey, Encode(password ?? string.Empty));
            PlayerPrefs.Save();
        }
        catch (Exception e)
        {
            Debug.LogWarning("[LegacyGwent] 保存自动登录凭据失败: " + e.GetType().Name);
        }
    }

    /// <summary>清除已保存的凭据（下次启动会重新显示登录框）。</summary>
    public static void ClearSavedCredentials()
    {
        PlayerPrefs.DeleteKey(UserPrefsKey);
        PlayerPrefs.DeleteKey(PassPrefsKey);
        PlayerPrefs.Save();
    }

    /// <summary>AutoLogin.txt 的完整路径（位于客户端 exe 同目录）。</summary>
    public static string CredentialFilePath
    {
        get
        {
            try
            {
                var directory = Path.GetDirectoryName(Application.dataPath);
                return string.IsNullOrEmpty(directory) ? CredentialFileName : Path.Combine(directory, CredentialFileName);
            }
            catch { return CredentialFileName; }
        }
    }

    /// <summary>
    /// TCP 探测目标端口是否在监听 —— 即“本地服务器是否已经启动”。
    /// 不发起业务请求，超时后返回 false，不改动任何状态。
    /// </summary>
    public static async Task<bool> IsServerListeningAsync(string serverUrl, int timeoutMilliseconds)
    {
        try
        {
            if (string.IsNullOrEmpty(serverUrl)) return false;
            if (!Uri.TryCreate(serverUrl.Trim(), UriKind.Absolute, out var uri)) return false;
            var port = uri.Port;
            if (port <= 0) port = string.Equals(uri.Scheme, "https", StringComparison.OrdinalIgnoreCase) ? 443 : 80;

            using (var client = new TcpClient())
            {
                var connectTask = client.ConnectAsync(uri.Host, port);
                var finished = await Task.WhenAny(connectTask, Task.Delay(timeoutMilliseconds)).ConfigureAwait(true);
                if (finished != connectTask)
                {
                    Debug.Log("[LegacyGwent] 自动登录: " + uri.Host + ":" + port + " 探测超时");
                    return false;
                }
                await connectTask; // 连接失败会在此抛出，由下面的 catch 处理
                return client.Connected;
            }
        }
        catch (Exception e)
        {
            Debug.Log("[LegacyGwent] 自动登录: 服务器端口探测失败 (" + e.GetType().Name + ")");
            return false;
        }
    }

    private static Credentials LoadCredentialsFromFile()
    {
        try
        {
            var directory = Path.GetDirectoryName(Application.dataPath);
            if (string.IsNullOrEmpty(directory)) return null;
            var path = Path.Combine(directory, CredentialFileName);
            if (!File.Exists(path)) return null;

            string username = null;
            var lines = File.ReadAllLines(path, Encoding.UTF8);
            foreach (var raw in lines)
            {
                var line = raw == null ? string.Empty : raw.Trim();
                if (line.Length == 0) continue;
                if (line.StartsWith("#") || line.StartsWith("//")) continue;
                if (username == null) { username = line; continue; }
                return new Credentials { Username = username, Password = line, Source = "file" };
            }
            // 只有账号没有密码：允许空密码账号
            if (username != null) return new Credentials { Username = username, Password = string.Empty, Source = "file" };
            return null;
        }
        catch (Exception e)
        {
            Debug.LogWarning("[LegacyGwent] 读取 AutoLogin.txt 失败: " + e.GetType().Name);
            return null;
        }
    }

    private static string ReadEnvironment(string name)
    {
        try { return Environment.GetEnvironmentVariable(name); }
        catch { return null; }
    }

    private static string Encode(string value)
    {
        if (string.IsNullOrEmpty(value)) return string.Empty;
        return Base64Prefix + Convert.ToBase64String(Encoding.UTF8.GetBytes(value));
    }

    private static string Decode(string value)
    {
        if (string.IsNullOrEmpty(value)) return string.Empty;
        if (!value.StartsWith(Base64Prefix, StringComparison.Ordinal)) return value;
        try { return Encoding.UTF8.GetString(Convert.FromBase64String(value.Substring(Base64Prefix.Length))); }
        catch { return string.Empty; }
    }
}
