using Alsein.Extensions.LifetimeAnnotations;
using Autofac;
using Microsoft.AspNetCore.SignalR.Client;
using Microsoft.AspNetCore.Http.Connections;
using Microsoft.Extensions.DependencyInjection;
using System;
using System.Linq;
using System.Reflection;
using UnityEngine;

public class Bootstrapper : MonoBehaviour
{
    private const string DefaultServerUrl = "http://106.15.38.165:5010";

    /// <summary>实际使用的服务器地址（环境变量 GWENT_SERVER_URL > Resources/ServerEndpoint > 默认值）。</summary>
    public static string ServerUrl { get; private set; }

    /// <summary>当前服务器是否为本机（本地回环）地址。</summary>
    public static bool IsLocalServer => IsLoopbackUrl(ServerUrl);

    public void Awake()
    {
        if (string.IsNullOrWhiteSpace(ServerUrl))
            ServerUrl = ResolveServerUrl();
        if (DependencyResolver.Container != null)
            return;
        var serverUrl = ServerUrl;
        var builder = new ContainerBuilder();
        builder.Register(x => DependencyResolver.Container).SingleInstance();
        builder.Register(
            x => new HubConnectionBuilder().WithUrl($"{serverUrl}/hub/gwent", HttpTransportType.WebSockets, options => { options.SkipNegotiation = true; })
                    .AddJsonProtocol(options => options.PayloadSerializerOptions.Converters.Add(new BoolConverter()))
                    .AddJsonProtocol(options => options.PayloadSerializerOptions.Converters.Add(new NullableBoolConverter()))
                    .AddJsonProtocol(options => options.PayloadSerializerOptions.Converters.Add(new IntArrayConverter()))
                    .AddJsonProtocol(options => options.PayloadSerializerOptions.Converters.Add(new StringIntDictionaryConverter()))
                    .AddJsonProtocol(options => options.PayloadSerializerOptions.Converters.Add(new PremiumDeckSelectionDictionaryConverter()))
                    .AddJsonProtocol(options => options.PayloadSerializerOptions.Converters.Add(new ListOperationConverter()))
                    .Build()
                    ).Named<HubConnection>("game").SingleInstance();
        //builder.Register(x => new HubConnectionBuilder().WithUrl("http://localhost:5005/hub/gwent").Build()).Named<HubConnection>("game").SingleInstance();

        DependencyResolver.Container = AutoRegisterService(builder).Build();
    }

    public ContainerBuilder AutoRegisterService(ContainerBuilder builder)
    {
        var assembly = Assembly.GetExecutingAssembly();
        var types = assembly.GetTypes();
        var services = types.Where(x => x.Name.EndsWith("Service") && x.IsClass && !x.IsAbstract && !x.IsGenericTypeDefinition);
        // services.Select(x => x.Name).ForAll(Debug.Log);//显示注入的服务都有哪些
        builder.RegisterTypes(services.Where(x => x.IsDefined(typeof(SingletonAttribute))).ToArray()).PropertiesAutowired().AsSelf().SingleInstance();
        builder.RegisterTypes(services.Where(x => x.IsDefined(typeof(ScopedAttribute))).ToArray()).PropertiesAutowired().AsSelf().InstancePerLifetimeScope();
        builder.RegisterTypes(services.Where(x => x.IsDefined(typeof(TransientAttribute))).ToArray()).PropertiesAutowired().AsSelf().InstancePerDependency();

        return builder;
    }

    /// <summary>解析服务器地址：环境变量 > Resources/ServerEndpoint > 默认官方地址。</summary>
    private static string ResolveServerUrl()
    {
        var serverUrl = Environment.GetEnvironmentVariable("GWENT_SERVER_URL");
        if (string.IsNullOrWhiteSpace(serverUrl))
        {
            var configuredEndpoint = Resources.Load<TextAsset>("ServerEndpoint");
            serverUrl = configuredEndpoint == null ? DefaultServerUrl : configuredEndpoint.text;
        }
        if (string.IsNullOrWhiteSpace(serverUrl))
            serverUrl = DefaultServerUrl;
        return serverUrl.Trim().TrimEnd('/');
    }

    /// <summary>判断地址是否指向本机（localhost / 127.x / ::1）。</summary>
    public static bool IsLoopbackUrl(string url)
    {
        if (string.IsNullOrWhiteSpace(url)) return false;
        if (!Uri.TryCreate(url.Trim(), UriKind.Absolute, out var uri)) return false;
        var host = uri.Host.Trim().Trim('[', ']');
        if (string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase)) return true;
        if (System.Net.IPAddress.TryParse(host, out var address)) return System.Net.IPAddress.IsLoopback(address);
        return false;
    }
}
