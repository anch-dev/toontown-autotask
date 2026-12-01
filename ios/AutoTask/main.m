// AutoTask iOS proof of concept: native WKWebView host + on-device capture/OCR
// + a JavaScript input bridge for the Toontown: Anywhere browser game.
#import <UIKit/UIKit.h>
#import <WebKit/WebKit.h>
#import <Vision/Vision.h>

#ifndef TTA_PAGE_URL
#define TTA_PAGE_URL @"https://toontown.puffsco.com/play/?install=0"
#endif

static NSString * const kBridgeScript = @"(function(){if(window.__autoTaskBridgeInstalled)return;window.__autoTaskBridgeInstalled=true;function target(){return document.querySelector('canvas')||document.activeElement||document.body||document;}var downTarget=null;window.__autoTask={key:function(type,key){var el=target();var code=key===' '?'Space':(key.length===1?'Key'+key.toUpperCase():key);var ev=new KeyboardEvent(type,{key:key,code:code,bubbles:true,cancelable:true,composed:true});el.dispatchEvent(ev);},pointer:function(type,x,y){var el=document.elementFromPoint(x,y)||target();var init={bubbles:true,cancelable:true,composed:true,clientX:x,clientY:y,screenX:x,screenY:y,pointerId:1,pointerType:'touch',isPrimary:true,button:0,buttons:type==='pointerup'?0:1};try{el.dispatchEvent(new PointerEvent(type,init));}catch(e){}var mouseType=type==='pointerdown'?'mousedown':(type==='pointerup'?'mouseup':'mousemove');el.dispatchEvent(new MouseEvent(mouseType,init));if(type==='pointerdown')downTarget=el;else if(type==='pointerup'){if(downTarget===el)el.dispatchEvent(new MouseEvent('click',init));downTarget=null;}},ready:function(){try{window.webkit.messageHandlers.autotask.postMessage({type:'ready',url:location.href});}catch(e){}}};window.__autoTask.ready();})();";

@interface GameViewController : UIViewController <WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler, NSURLSessionWebSocketDelegate>
@property(nonatomic,strong) WKWebView *web;
@property(nonatomic,strong) UIView *panel;
@property(nonatomic,strong) UILabel *status;
@property(nonatomic,strong) UIButton *toggle;
@property(nonatomic,assign) BOOL panelVisible;
@property(nonatomic,strong) NSMutableSet<NSString *> *heldKeys;
@property(nonatomic,strong) UITextField *bridgeHost;
@property(nonatomic,strong) UITextField *bridgeToken;
@property(nonatomic,strong) NSURLSession *bridgeSession;
@property(nonatomic,strong) NSURLSessionWebSocketTask *bridgeSocket;
@property(nonatomic,strong) NSTimer *frameTimer;
@property(nonatomic,assign) BOOL snapshotInFlight;
@end

@implementation GameViewController

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.blackColor;
    self.heldKeys = [NSMutableSet set];
    [[NSNotificationCenter defaultCenter] addObserver:self selector:@selector(applicationWillResignActive:) name:UIApplicationWillResignActiveNotification object:nil];

    WKWebViewConfiguration *config = [WKWebViewConfiguration new];
    config.allowsInlineMediaPlayback = YES;
    config.mediaTypesRequiringUserActionForPlayback = WKAudiovisualMediaTypeNone;
    config.applicationNameForUserAgent = @"AutoTask-iOS/0.1";
    config.websiteDataStore = WKWebsiteDataStore.defaultDataStore;
    [config.userContentController addUserScript:[[WKUserScript alloc] initWithSource:kBridgeScript injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:NO]];
    [config.userContentController addScriptMessageHandler:self name:@"autotask"];

    self.web = [[WKWebView alloc] initWithFrame:self.view.bounds configuration:config];
    self.web.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    self.web.navigationDelegate = self;
    self.web.UIDelegate = self;
    self.web.opaque = NO;
    self.web.backgroundColor = UIColor.blackColor;
    self.web.scrollView.backgroundColor = UIColor.blackColor;
    self.web.scrollView.scrollEnabled = NO;
    self.web.scrollView.bounces = NO;
    if (@available(iOS 16.4, *)) self.web.inspectable = YES;
    [self.view addSubview:self.web];

    [self buildOverlay];
    [self.web loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:TTA_PAGE_URL]
        cachePolicy:NSURLRequestUseProtocolCachePolicy timeoutInterval:60]];
    [[UIApplication sharedApplication] setIdleTimerDisabled:YES];
}

- (void)buildOverlay {
    self.toggle = [UIButton buttonWithType:UIButtonTypeSystem];
    self.toggle.frame = CGRectMake(16, 14, 104, 38);
    self.toggle.autoresizingMask = UIViewAutoresizingFlexibleRightMargin | UIViewAutoresizingFlexibleBottomMargin;
    [self.toggle setTitle:@"AutoTask" forState:UIControlStateNormal];
    self.toggle.tintColor = UIColor.whiteColor;
    self.toggle.backgroundColor = [UIColor colorWithWhite:0 alpha:0.72];
    self.toggle.layer.cornerRadius = 10;
    [self.toggle addTarget:self action:@selector(togglePanel) forControlEvents:UIControlEventTouchUpInside];
    [self.view addSubview:self.toggle];

    self.panel = [[UIView alloc] initWithFrame:CGRectMake(14, 60, 290, 310)];
    self.panel.autoresizingMask = UIViewAutoresizingFlexibleRightMargin | UIViewAutoresizingFlexibleBottomMargin;
    self.panel.backgroundColor = [UIColor colorWithWhite:0.06 alpha:0.92];
    self.panel.layer.cornerRadius = 14;
    self.panel.layer.borderWidth = 1;
    self.panel.layer.borderColor = [UIColor colorWithWhite:1 alpha:0.2].CGColor;
    [self.view addSubview:self.panel];

    self.status = [[UILabel alloc] initWithFrame:CGRectMake(12, 8, 266, 34)];
    self.status.text = @"Connecting to Toontown…";
    self.status.textColor = UIColor.whiteColor;
    self.status.font = [UIFont systemFontOfSize:12 weight:UIFontWeightMedium];
    self.status.numberOfLines = 2;
    [self.panel addSubview:self.status];

    self.bridgeHost = [[UITextField alloc] initWithFrame:CGRectMake(12, 42, 180, 32)];
    self.bridgeHost.placeholder = @"PC LAN IP (e.g. 192.168.1.20)";
    self.bridgeHost.keyboardType = UIKeyboardTypeNumbersAndPunctuation;
    self.bridgeHost.autocorrectionType = UITextAutocorrectionTypeNo;
    self.bridgeHost.autocapitalizationType = UITextAutocapitalizationTypeNone;
    self.bridgeHost.textColor = UIColor.whiteColor;
    self.bridgeHost.font = [UIFont systemFontOfSize:11];
    self.bridgeHost.backgroundColor = [UIColor colorWithWhite:0.2 alpha:1];
    self.bridgeHost.layer.cornerRadius = 6;
    [self.panel addSubview:self.bridgeHost];
    UIButton *connect = [UIButton buttonWithType:UIButtonTypeSystem];
    connect.frame = CGRectMake(198, 42, 78, 32);
    [connect setTitle:@"Connect" forState:UIControlStateNormal];
    connect.tintColor = UIColor.whiteColor;
    connect.backgroundColor = [UIColor colorWithRed:0.12 green:0.35 blue:0.58 alpha:1];
    connect.layer.cornerRadius = 7;
    [connect addTarget:self action:@selector(connectBridge) forControlEvents:UIControlEventTouchUpInside];
    [self.panel addSubview:connect];

    self.bridgeToken = [[UITextField alloc] initWithFrame:CGRectMake(12, 80, 264, 30)];
    self.bridgeToken.placeholder = @"Bridge token (shown in Windows console)";
    self.bridgeToken.secureTextEntry = YES;
    self.bridgeToken.autocorrectionType = UITextAutocorrectionTypeNo;
    self.bridgeToken.autocapitalizationType = UITextAutocapitalizationTypeNone;
    self.bridgeToken.textColor = UIColor.whiteColor;
    self.bridgeToken.font = [UIFont systemFontOfSize:11];
    self.bridgeToken.backgroundColor = [UIColor colorWithWhite:0.2 alpha:1];
    self.bridgeToken.layer.cornerRadius = 6;
    self.bridgeToken.textContentType = UITextContentTypePassword;
    [self.panel addSubview:self.bridgeToken];

    [self addHoldButton:@"↑" key:@"ArrowUp" frame:CGRectMake(64, 116, 48, 42)];
    [self addHoldButton:@"←" key:@"ArrowLeft" frame:CGRectMake(12, 162, 48, 42)];
    [self addHoldButton:@"↓" key:@"ArrowDown" frame:CGRectMake(64, 162, 48, 42)];
    [self addHoldButton:@"→" key:@"ArrowRight" frame:CGRectMake(116, 162, 48, 42)];
    [self addHoldButton:@"Ctrl" key:@"Control" frame:CGRectMake(204, 130, 60, 42)];
    [self addHoldButton:@"Shift" key:@"Shift" frame:CGRectMake(204, 178, 60, 42)];

    UIButton *capture = [UIButton buttonWithType:UIButtonTypeSystem];
    capture.frame = CGRectMake(12, 232, 124, 36);
    [capture setTitle:@"Capture + OCR" forState:UIControlStateNormal];
    capture.tintColor = UIColor.whiteColor;
    capture.backgroundColor = [UIColor colorWithRed:0.12 green:0.35 blue:0.58 alpha:1];
    capture.layer.cornerRadius = 8;
    [capture addTarget:self action:@selector(captureAndRead) forControlEvents:UIControlEventTouchUpInside];
    [self.panel addSubview:capture];

    UIButton *release = [UIButton buttonWithType:UIButtonTypeSystem];
    release.frame = CGRectMake(146, 232, 118, 36);
    [release setTitle:@"Release keys" forState:UIControlStateNormal];
    release.tintColor = UIColor.whiteColor;
    release.backgroundColor = [UIColor colorWithWhite:0.25 alpha:1];
    release.layer.cornerRadius = 8;
    [release addTarget:self action:@selector(releaseAllKeys) forControlEvents:UIControlEventTouchUpInside];
    [self.panel addSubview:release];

    self.panel.hidden = YES;
}

- (void)addHoldButton:(NSString *)title key:(NSString *)key frame:(CGRect)frame {
    UIButton *button = [UIButton buttonWithType:UIButtonTypeSystem];
    button.frame = frame;
    [button setTitle:title forState:UIControlStateNormal];
    button.titleLabel.font = [UIFont boldSystemFontOfSize:19];
    button.tintColor = UIColor.whiteColor;
    button.backgroundColor = [UIColor colorWithWhite:0.23 alpha:1];
    button.layer.cornerRadius = 8;
    button.accessibilityIdentifier = key;
    [button addTarget:self action:@selector(keyDown:) forControlEvents:UIControlEventTouchDown];
    [button addTarget:self action:@selector(keyUp:) forControlEvents:UIControlEventTouchUpInside | UIControlEventTouchUpOutside | UIControlEventTouchCancel];
    [self.panel addSubview:button];
}

- (void)togglePanel {
    self.panelVisible = !self.panelVisible;
    self.panel.hidden = !self.panelVisible;
}

- (void)sendJS:(NSString *)script {
    if (!self.web || !self.web.URL) return;
    [self.web evaluateJavaScript:script completionHandler:^(id result, NSError *error) {
        if (error) NSLog(@"AutoTask JS bridge: %@", error.localizedDescription);
    }];
}

- (void)keyDown:(UIButton *)sender {
    NSString *key = sender.accessibilityIdentifier;
    if (!key.length || [self.heldKeys containsObject:key]) return;
    [self.heldKeys addObject:key];
    [self sendJS:[NSString stringWithFormat:@"window.__autoTask&&window.__autoTask.key('keydown',%@)", [self jsString:key]]];
}

- (void)keyUp:(UIButton *)sender {
    NSString *key = sender.accessibilityIdentifier;
    if (!key.length) return;
    [self sendJS:[NSString stringWithFormat:@"window.__autoTask&&window.__autoTask.key('keyup',%@)", [self jsString:key]]];
    [self.heldKeys removeObject:key];
}

- (NSString *)jsString:(NSString *)value {
    NSData *data = [NSJSONSerialization dataWithJSONObject:@[value] options:NSJSONWritingFragmentsAllowed error:nil];
    NSString *array = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    return [array substringWithRange:NSMakeRange(1, array.length - 2)];
}

- (void)releaseAllKeys {
    for (NSString *key in self.heldKeys.allObjects) {
        [self sendJS:[NSString stringWithFormat:@"window.__autoTask&&window.__autoTask.key('keyup',%@)", [self jsString:key]]];
    }
    [self.heldKeys removeAllObjects];
}

- (void)captureAndRead {
    if (@available(iOS 11.0, *)) {
        WKSnapshotConfiguration *configuration = [WKSnapshotConfiguration new];
        configuration.afterScreenUpdates = YES;
        __weak typeof(self) weakSelf = self;
        [self.web takeSnapshotWithConfiguration:configuration completionHandler:^(UIImage *image, NSError *error) {
            if (!image || error) {
                dispatch_async(dispatch_get_main_queue(), ^{ weakSelf.status.text = [NSString stringWithFormat:@"Capture failed: %@", error.localizedDescription ?: @"unknown error"]; });
                return;
            }
            [weakSelf recognizeTextInImage:image];
        }];
    }
}

- (void)recognizeTextInImage:(UIImage *)image {
    CGImageRef cgImage = image.CGImage;
    if (!cgImage) return;
    VNRecognizeTextRequest *request = [VNRecognizeTextRequest new];
    request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    request.usesLanguageCorrection = NO;
    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:cgImage options:@{}];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSError *error = nil;
        [handler performRequests:@[request] error:&error];
        NSMutableArray<NSString *> *lines = [NSMutableArray array];
        for (VNRecognizedTextObservation *observation in request.results) {
            VNRecognizedText *candidate = [observation topCandidates:1].firstObject;
            if (candidate.string.length) [lines addObject:candidate.string];
        }
        NSString *summary = lines.count ? [lines componentsJoinedByString:@" · "] : @"No readable text found";
        if (summary.length > 170) summary = [[summary substringToIndex:167] stringByAppendingString:@"…"];
        dispatch_async(dispatch_get_main_queue(), ^{
            self.status.text = error ? [NSString stringWithFormat:@"OCR failed: %@", error.localizedDescription] : [NSString stringWithFormat:@"Capture OK · %lu text regions · %@", (unsigned long)lines.count, summary];
        });
    });
}

- (void)connectBridge {
    [self.bridgeHost resignFirstResponder];
    NSString *host = [self.bridgeHost.text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    if (!host.length) { self.status.text = @"Enter the Windows PC LAN IP"; return; }
    NSString *token = [self.bridgeToken.text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    if (!token.length) { self.status.text = @"Enter the bridge token shown on Windows"; return; }
    NSURLComponents *components = [NSURLComponents new];
    components.scheme = @"ws"; components.host = host; components.port = @8765; components.path = @"/device";
    components.queryItems = @[[NSURLQueryItem queryItemWithName:@"token" value:token]];
    NSURL *url = components.URL;
    if (!url) { self.status.text = @"Invalid bridge address"; return; }
    [self.bridgeSocket cancelWithCloseCode:NSURLSessionWebSocketCloseCodeGoingAway reason:nil];
    self.bridgeSession = [NSURLSession sessionWithConfiguration:NSURLSessionConfiguration.defaultSessionConfiguration delegate:self delegateQueue:[NSOperationQueue mainQueue]];
    self.bridgeSocket = [self.bridgeSession webSocketTaskWithURL:url];
    [self.bridgeSocket resume];
    self.status.text = [NSString stringWithFormat:@"Connecting to PC at %@…", host];
    [self receiveBridgeMessage];
}
- (void)receiveBridgeMessage {
    NSURLSessionWebSocketTask *socket = self.bridgeSocket;
    if (!socket) return;
    __weak typeof(self) weakSelf = self;
    [socket receiveMessageWithCompletionHandler:^(NSURLSessionWebSocketMessage *message, NSError *error) {
        if (error) {
            dispatch_async(dispatch_get_main_queue(), ^{
                weakSelf.status.text = [NSString stringWithFormat:@"Bridge disconnected: %@", error.localizedDescription];
                [weakSelf.frameTimer invalidate]; weakSelf.frameTimer = nil;
                [weakSelf releaseAllKeys];
            });
            return;
        }
        if (message.type == NSURLSessionWebSocketMessageTypeString) {
            NSData *data = [message.string dataUsingEncoding:NSUTF8StringEncoding];
            NSDictionary *command = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
            [weakSelf applyBridgeCommand:command];
        }
        [weakSelf receiveBridgeMessage];
    }];
}
- (void)applyBridgeCommand:(NSDictionary *)command {
    if (![command[@"type"] isEqual:@"input"]) return;
    NSString *action = command[@"action"], *key = command[@"key"];
    if (([action isEqual:@"keyDown"] || [action isEqual:@"keyUp"] || [action isEqual:@"keyPress"]) && key.length) {
        NSString *down = [NSString stringWithFormat:@"window.__autoTask&&window.__autoTask.key('keydown',%@)", [self jsString:key]];
        NSString *up = [NSString stringWithFormat:@"window.__autoTask&&window.__autoTask.key('keyup',%@)", [self jsString:key]];
        if ([action isEqual:@"keyDown"]) { [self.heldKeys addObject:key]; [self sendJS:down]; }
        else if ([action isEqual:@"keyUp"]) { [self.heldKeys removeObject:key]; [self sendJS:up]; }
        else [self sendJS:[NSString stringWithFormat:@"%@;%@", down, up]];
    } else if ([action isEqual:@"pointerDown"] || [action isEqual:@"pointerUp"] || [action isEqual:@"pointerMove"] || [action isEqual:@"click"]) {
        NSNumber *x = command[@"x"] ?: @0, *y = command[@"y"] ?: @0;
        if ([action isEqual:@"click"]) {
            [self sendJS:[NSString stringWithFormat:@"window.__autoTask&&window.__autoTask.pointer('pointerdown',%@,%@);window.__autoTask&&window.__autoTask.pointer('pointerup',%@,%@)", x, y, x, y]];
        } else {
            NSString *type = [action isEqual:@"pointerDown"] ? @"pointerdown" : ([action isEqual:@"pointerUp"] ? @"pointerup" : @"pointermove");
            [self sendJS:[NSString stringWithFormat:@"window.__autoTask&&window.__autoTask.pointer('%@',%@,%@)", type, x, y]];
        }
    }
}
- (void)startFrameStream {
    if (self.frameTimer) return;
    self.frameTimer = [NSTimer scheduledTimerWithTimeInterval:0.2 target:self selector:@selector(sendBridgeFrame) userInfo:nil repeats:YES];
}
- (void)sendBridgeFrame {
    if (self.snapshotInFlight || !self.bridgeSocket) return;
    self.snapshotInFlight = YES;
    WKSnapshotConfiguration *configuration = [WKSnapshotConfiguration new];
    configuration.afterScreenUpdates = NO;
    __weak typeof(self) weakSelf = self;
    [self.web takeSnapshotWithConfiguration:configuration completionHandler:^(UIImage *image, NSError *error) {
        weakSelf.snapshotInFlight = NO;
        if (!image || error || !weakSelf.bridgeSocket) return;
        NSData *jpeg = UIImageJPEGRepresentation(image, 0.62);
        if (!jpeg) return;
        NSString *meta = [NSString stringWithFormat:@"{\"type\":\"frameMeta\",\"width\":%.0f,\"height\":%.0f}", weakSelf.web.bounds.size.width, weakSelf.web.bounds.size.height];
        [weakSelf.bridgeSocket sendMessage:[[NSURLSessionWebSocketMessage alloc] initWithString:meta] completionHandler:nil];
        [weakSelf.bridgeSocket sendMessage:[[NSURLSessionWebSocketMessage alloc] initWithData:jpeg] completionHandler:^(NSError *sendError) {
            if (sendError) NSLog(@"AutoTask frame stream: %@", sendError.localizedDescription);
        }];
    }];
}
- (void)URLSession:(NSURLSession *)session webSocketTask:(NSURLSessionWebSocketTask *)webSocketTask didOpenWithProtocol:(NSString *)protocol {
    self.status.text = @"PC bridge connected · streaming game frames";
    [self startFrameStream];
}
- (void)URLSession:(NSURLSession *)session webSocketTask:(NSURLSessionWebSocketTask *)webSocketTask didCloseWithCode:(NSURLSessionWebSocketCloseCode)closeCode reason:(NSData *)reason {
    [self.frameTimer invalidate]; self.frameTimer = nil;
    [self releaseAllKeys];
    self.status.text = @"PC bridge closed";
}
- (void)userContentController:(WKUserContentController *)userContentController didReceiveScriptMessage:(WKScriptMessage *)message {
    if (![message.body isKindOfClass:NSDictionary.class]) return;
    NSDictionary *body = (NSDictionary *)message.body;
    if ([body[@"type"] isEqual:@"ready"]) {
        dispatch_async(dispatch_get_main_queue(), ^{ self.status.text = @"Game page ready · native bridge connected"; });
    }
}

- (void)webView:(WKWebView *)webView didStartProvisionalNavigation:(WKNavigation *)navigation {
    self.status.text = @"Loading Toontown…";
}
- (void)webView:(WKWebView *)webView didFinishNavigation:(WKNavigation *)navigation {
    self.status.text = @"Game loaded · waiting for bridge";
}
- (void)webView:(WKWebView *)webView didFailProvisionalNavigation:(WKNavigation *)navigation withError:(NSError *)error {
    self.status.text = [NSString stringWithFormat:@"Load failed: %@", error.localizedDescription];
}
- (void)webViewWebContentProcessDidTerminate:(WKWebView *)webView {
    [self releaseAllKeys];
    self.status.text = @"Web content restarted · reloading";
    [webView reload];
}

- (void)applicationWillResignActive:(NSNotification *)note {
    [self releaseAllKeys];
}
- (void)dealloc { [self.frameTimer invalidate]; [self.bridgeSocket cancel]; [self.bridgeSession invalidateAndCancel]; }
- (BOOL)prefersStatusBarHidden { return YES; }
- (BOOL)prefersHomeIndicatorAutoHidden { return YES; }
- (UIRectEdge)preferredScreenEdgesDeferringSystemGestures { return UIRectEdgeAll; }
- (UIInterfaceOrientationMask)supportedInterfaceOrientations { return UIInterfaceOrientationMaskLandscape; }

@end

@interface AppDelegate : UIResponder <UIApplicationDelegate>
@end
@implementation AppDelegate
- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)launchOptions {
    return YES;
}
@end

@interface SceneDelegate : UIResponder <UIWindowSceneDelegate>
@property(nonatomic,strong) UIWindow *window;
@end
@implementation SceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    if (![scene isKindOfClass:UIWindowScene.class]) return;
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.window.rootViewController = [GameViewController new];
    [self.window makeKeyAndVisible];
}
@end

int main(int argc, char *argv[]) {
    @autoreleasepool { return UIApplicationMain(argc, argv, nil, NSStringFromClass(AppDelegate.class)); }
}
