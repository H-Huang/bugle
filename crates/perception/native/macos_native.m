#import <Accelerate/Accelerate.h>
#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#import <ApplicationServices/ApplicationServices.h>
#import <Carbon/Carbon.h>
#import <CoreAudio/CoreAudio.h>
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140200
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#endif
#import <CoreGraphics/CoreGraphics.h>
#import <CoreML/CoreML.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreMediaIO/CoreMediaIO.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <Speech/Speech.h>
#import <Vision/Vision.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void hud_free_string(char *ptr) {
    if (ptr != NULL) {
        free(ptr);
    }
}

void hud_free_bytes(uint8_t *ptr) {
    if (ptr != NULL) {
        free(ptr);
    }
}

bool hud_macos_is_secure_input_enabled(void) {
    return IsSecureEventInputEnabled() ? true : false;
}

// Fast in-process macOS global appearance check via CoreFoundation preferences
// (replaces spawning `/usr/bin/defaults read -g AppleInterfaceStyle`).
// Returns 1 for Dark Mode, 0 for Light Mode, -1 if unavailable.
int32_t hud_macos_interface_style_is_dark(void) {
    @autoreleasepool {
        CFPropertyListRef val = CFPreferencesCopyAppValue(
            CFSTR("AppleInterfaceStyle"),
            kCFPreferencesAnyApplication
        );
        if (val == NULL) {
            // Key absent in macOS global preferences means Light appearance.
            return 0;
        }
        int32_t res = 0;
        if (CFGetTypeID(val) == CFStringGetTypeID()) {
            if (CFStringCompare((CFStringRef)val, CFSTR("Dark"), kCFCompareCaseInsensitive) == kCFCompareEqualTo) {
                res = 1;
            }
        }
        CFRelease(val);
        return res;
    }
}

char *hud_macos_pid_bundle_id(int32_t pid) {
    if (pid <= 0) {
        return NULL;
    }
    @autoreleasepool {
        NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)pid];
        NSString *bid = app.bundleIdentifier;
        if (bid == nil || bid.length == 0) {
            return NULL;
        }
        const char *utf8 = [bid UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

static _Atomic bool g_hud_stealth_active = false;
static bool g_hud_stealth_observers_installed = false;
static NSImage *g_hud_saved_app_icon = nil;

void hud_set_macos_dock_icon_png(const uint8_t *bytes, size_t len) {
    if (bytes == NULL || len == 0) {
        return;
    }
    NSData *data = [NSData dataWithBytes:bytes length:len];
    void (^applyIcon)(void) = ^{
        NSImage *img = [[NSImage alloc] initWithData:data];
        if (img != nil) {
            g_hud_saved_app_icon = img;
            if ([NSApp activationPolicy] == NSApplicationActivationPolicyRegular) {
                [NSApp setApplicationIconImage:img];
                [[NSApp dockTile] display];
            }
        }
    };
    if ([NSThread isMainThread]) {
        applyIcon();
    } else {
        dispatch_sync(dispatch_get_main_queue(), applyIcon);
    }
}

static void hud_apply_sharing_type_to_window(NSWindow *window, BOOL exclude) {
    if (!window) return;
    NSWindowSharingType target = exclude ? NSWindowSharingNone : NSWindowSharingReadOnly;
    if ([window sharingType] != target) {
        [window setSharingType:target];
    }
    for (NSWindow *child in [window childWindows]) {
        if ([child sharingType] != target) {
            [child setSharingType:target];
        }
    }
}

static void hud_apply_sharing_type_to_all_windows(BOOL exclude) {
    for (NSWindow *w in [NSApp windows]) {
        hud_apply_sharing_type_to_window(w, exclude);
    }
}

static void hud_ensure_stealth_observers_on_main(void) {
    if (g_hud_stealth_observers_installed) {
        return;
    }
    g_hud_stealth_observers_installed = true;
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    NSArray<NSNotificationName> *names = @[
        NSWindowDidBecomeKeyNotification,
        NSWindowDidExposeNotification,
        NSWindowDidUpdateNotification,
        NSWindowDidChangeOcclusionStateNotification,
    ];
    for (NSNotificationName name in names) {
        [nc addObserverForName:name
                        object:nil
                         queue:[NSOperationQueue mainQueue]
                    usingBlock:^(NSNotification *note) {
                        if (!atomic_load(&g_hud_stealth_active)) {
                            return;
                        }
                        if ([note.object isKindOfClass:[NSWindow class]]) {
                            hud_apply_sharing_type_to_window((NSWindow *)note.object, YES);
                        }
                        hud_apply_sharing_type_to_all_windows(YES);
                    }];
    }
}

void hud_configure_macos_window(void *ns_window_ptr, bool exclude_from_capture, bool all_spaces) {
    if (ns_window_ptr == NULL) {
        return;
    }

    void (^applyConfig)(void) = ^{
        NSWindow *window = (__bridge NSWindow *)ns_window_ptr;
        if (!window) return;

        atomic_store(&g_hud_stealth_active, exclude_from_capture);
        hud_ensure_stealth_observers_on_main();

        BOOL wasVisible = [window isVisible];

        // Float cleanly above normal and fullscreen windows while keeping
        // native menus, popups, tooltips, and accessibility working normally.
        [window setLevel:NSFloatingWindowLevel];
        [window setHidesOnDeactivate:NO];
        [window setCanHide:NO];
        [window setHasShadow:YES];
        [window setOpaque:NO];
        [window setBackgroundColor:[NSColor clearColor]];

        if (all_spaces) {
            NSWindowCollectionBehavior behavior =
                NSWindowCollectionBehaviorCanJoinAllSpaces |
                NSWindowCollectionBehaviorFullScreenAuxiliary;
            [window setCollectionBehavior:behavior];
        }

        // Hide Dock icon, Cmd+Tab switcher entry, and top-left macOS app menu while Stealth is ON.
        // Snapshot the current app icon before switching to Accessory so restoring Regular
        // in unbundled dev builds (`tauri dev`) never falls back to macOS's generic `exec` icon.
        if (g_hud_saved_app_icon == nil && [NSApp activationPolicy] == NSApplicationActivationPolicyRegular) {
            NSImage *cur = [NSApp applicationIconImage];
            if (cur != nil) {
                g_hud_saved_app_icon = [cur copy];
            }
        }
        NSApplicationActivationPolicy desiredPolicy = exclude_from_capture
            ? NSApplicationActivationPolicyAccessory
            : NSApplicationActivationPolicyRegular;
        if ([NSApp activationPolicy] != desiredPolicy) {
            [NSApp setActivationPolicy:desiredPolicy];
            if (desiredPolicy == NSApplicationActivationPolicyRegular && g_hud_saved_app_icon != nil) {
                [NSApp setApplicationIconImage:g_hud_saved_app_icon];
                [[NSApp dockTile] display];
            }
        }

        // Protect both the main HUD window AND every app/child/popup window.
        hud_apply_sharing_type_to_window(window, exclude_from_capture ? YES : NO);
        hud_apply_sharing_type_to_all_windows(exclude_from_capture ? YES : NO);

        if (wasVisible && exclude_from_capture) {
            [window orderFrontRegardless];
            hud_apply_sharing_type_to_window(window, YES);
        }
    };

    if ([NSThread isMainThread]) {
        applyConfig();
    } else {
        dispatch_sync(dispatch_get_main_queue(), applyConfig);
    }
}

void hud_configure_macos_anchor_window(void *ns_window_ptr, bool exclude_from_capture) {
    if (ns_window_ptr == NULL) {
        return;
    }

    void (^applyConfig)(void) = ^{
        NSWindow *window = (__bridge NSWindow *)ns_window_ptr;
        if (!window) return;

        hud_ensure_stealth_observers_on_main();
        [window setLevel:NSFloatingWindowLevel];
        [window setHidesOnDeactivate:NO];
        [window setCanHide:NO];
        [window setHasShadow:NO];
        [window setOpaque:NO];
        [window setBackgroundColor:[NSColor clearColor]];
        [window setCollectionBehavior:(
            NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorFullScreenAuxiliary |
            NSWindowCollectionBehaviorTransient
        )];
        hud_apply_sharing_type_to_window(window, exclude_from_capture ? YES : NO);
    };

    if ([NSThread isMainThread]) {
        applyConfig();
    } else {
        dispatch_sync(dispatch_get_main_queue(), applyConfig);
    }
}

void hud_show_macos_anchor_window(
    void *ns_window_ptr,
    double ax_x,
    double ax_y,
    double w,
    double h,
    bool show_now
) {
    if (ns_window_ptr == NULL || w <= 1.0 || h <= 1.0) {
        return;
    }

    void (^applyFrame)(void) = ^{
        NSWindow *window = (__bridge NSWindow *)ns_window_ptr;
        if (!window) return;

        double primaryH = CGDisplayBounds(CGMainDisplayID()).size.height;
        double cocoaX = ax_x;
        double cocoaY = primaryH - (ax_y + h);

        // Find the NSScreen containing the anchor center (or fallback to mainScreen)
        // and clamp cleanly inside its visibleFrame so the pill/popover never clips off-screen.
        NSPoint centerPt = NSMakePoint(cocoaX + w * 0.5, cocoaY + h * 0.5);
        NSScreen *targetScreen = nil;
        for (NSScreen *scr in [NSScreen screens]) {
            if (NSPointInRect(centerPt, scr.frame)) {
                targetScreen = scr;
                break;
            }
        }
        if (targetScreen == nil) {
            targetScreen = [NSScreen mainScreen] ?: [[NSScreen screens] firstObject];
        }
        if (targetScreen != nil) {
            NSRect vf = targetScreen.visibleFrame;
            double pad = 8.0;
            double minX = vf.origin.x + pad;
            double maxX = vf.origin.x + vf.size.width - w - pad;
            double minY = vf.origin.y + pad;
            double maxY = vf.origin.y + vf.size.height - h - pad;
            if (maxX >= minX) {
                if (cocoaX < minX) cocoaX = minX;
                if (cocoaX > maxX) cocoaX = maxX;
            }
            if (maxY >= minY) {
                if (cocoaY < minY) cocoaY = minY;
                if (cocoaY > maxY) cocoaY = maxY;
            }
        }

        NSRect targetRect = NSMakeRect(cocoaX, cocoaY, w, h);
        [window setFrame:targetRect display:YES];
        if (show_now) {
            if (atomic_load(&g_hud_stealth_active)) {
                hud_apply_sharing_type_to_window(window, YES);
            }
            [window orderFrontRegardless];
        }
    };

    if ([NSThread isMainThread]) {
        applyFrame();
    } else {
        dispatch_sync(dispatch_get_main_queue(), applyFrame);
    }
}

typedef struct {
    bool main_window_sharing_none;
    bool all_app_windows_sharing_none;
    bool dock_and_menu_hidden;
    uint32_t cg_onscreen_window_count;
    uint32_t cg_unprotected_window_count;
    bool sck_checked;
    bool sck_hidden;
} HudMacosStealthReport;

void hud_verify_macos_stealth(void *ns_window_ptr, HudMacosStealthReport *out_report) {
    if (out_report == NULL) {
        return;
    }
    memset(out_report, 0, sizeof(HudMacosStealthReport));

    __block bool main_sharing_none = false;
    __block bool all_sharing_none = true;
    __block bool dock_hidden = false;
    __block CGWindowID main_wid = 0;

    void (^readAppKit)(void) = ^{
        NSWindow *mainWin = (__bridge NSWindow *)ns_window_ptr;
        if (mainWin != nil) {
            main_sharing_none = ([mainWin sharingType] == NSWindowSharingNone);
            main_wid = (CGWindowID)[mainWin windowNumber];
        }
        for (NSWindow *w in [NSApp windows]) {
            if ([w isVisible] && [w sharingType] != NSWindowSharingNone) {
                all_sharing_none = false;
                break;
            }
        }
        dock_hidden = ([NSApp activationPolicy] == NSApplicationActivationPolicyAccessory);
    };

    if ([NSThread isMainThread]) {
        readAppKit();
    } else {
        dispatch_sync(dispatch_get_main_queue(), readAppKit);
    }

    out_report->main_window_sharing_none = main_sharing_none;
    out_report->all_app_windows_sharing_none = all_sharing_none;
    out_report->dock_and_menu_hidden = dock_hidden;

    // 1. Verify directly against macOS WindowServer (`CGWindowListCopyWindowInfo`).
    pid_t selfPid = getpid();
    uint32_t onscreen_count = 0;
    uint32_t unprotected_count = 0;
    @autoreleasepool {
        CFArrayRef list = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID);
        if (list != NULL) {
            NSArray *windows = (__bridge NSArray *)list;
            for (NSDictionary *info in windows) {
                NSNumber *pidNum = info[(id)kCGWindowOwnerPID];
                if (!pidNum || [pidNum intValue] != (int)selfPid) {
                    continue;
                }
                CGRect bounds = CGRectZero;
                NSDictionary *boundsDict = info[(id)kCGWindowBounds];
                if (boundsDict) {
                    CGRectMakeWithDictionaryRepresentation((__bridge CFDictionaryRef)boundsDict, &bounds);
                }
                CGWindowID wid = (CGWindowID)[info[(id)kCGWindowNumber] unsignedIntValue];
                if (wid != main_wid && (bounds.size.width <= 1.0 || bounds.size.height <= 1.0)) {
                    continue;
                }
                onscreen_count += 1;
                NSNumber *sharingNum = info[(id)kCGWindowSharingState];
                int sharing = sharingNum ? [sharingNum intValue] : -1;
                if (sharing != kCGWindowSharingNone) {
                    unprotected_count += 1;
                }
            }
            CFRelease(list);
        }
    }
    out_report->cg_onscreen_window_count = onscreen_count;
    out_report->cg_unprotected_window_count = unprotected_count;

    // 2. Verify directly against ScreenCaptureKit (`SCShareableContent`), the exact API used by
    //    Zoom, Google Meet/Chrome, Slack, Teams, Loom, and OBS on modern macOS.
    if (@available(macOS 12.3, *)) {
        if (CGPreflightScreenCaptureAccess()) {
            __block bool sck_checked = false;
            __block bool sck_found_visible = false;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                       onScreenWindowsOnly:YES
                                                         completionHandler:^(SCShareableContent *content, NSError *error) {
                if (error == nil && content != nil) {
                    sck_checked = true;
                    for (SCWindow *sw in content.windows) {
                        if (sw.owningApplication != nil && sw.owningApplication.processID == selfPid) {
                            if (sw.windowID == main_wid ||
                                (sw.isOnScreen && sw.frame.size.width > 1.0 && sw.frame.size.height > 1.0)) {
                                sck_found_visible = true;
                                break;
                            }
                        }
                    }
                }
                dispatch_semaphore_signal(sem);
            }];
            dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.5 * NSEC_PER_SEC));
            if (dispatch_semaphore_wait(sem, timeout) == 0 && sck_checked) {
                out_report->sck_checked = true;
                out_report->sck_hidden = !sck_found_visible;
            }
        }
    }
}

bool hud_check_screen_recording_permission(void) {
    if (@available(macOS 10.15, *)) {
        return CGPreflightScreenCaptureAccess();
    }
    return true;
}

bool hud_request_screen_recording_permission(void) {
    if (@available(macOS 10.15, *)) {
        return CGRequestScreenCaptureAccess();
    }
    return true;
}

bool hud_check_accessibility_permission(void) {
    return AXIsProcessTrusted();
}

bool hud_request_accessibility_permission(void) {
    @autoreleasepool {
        NSDictionary *options = @{(__bridge id)kAXTrustedCheckOptionPrompt : @YES};
        return AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)options);
    }
}

bool hud_check_microphone_permission(void) {
    if (@available(macOS 10.14, *)) {
        @autoreleasepool {
            AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
            return status == AVAuthorizationStatusAuthorized;
        }
    }
    return true;
}

void hud_request_microphone_permission(void) {
    if (@available(macOS 10.14, *)) {
        @autoreleasepool {
            [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
                (void)granted;
            }];
        }
    }
}

char *hud_vision_ocr_image_bytes(const uint8_t *bytes, size_t len) {
    if (bytes == NULL || len == 0) {
        return NULL;
    }

    if (@available(macOS 10.15, *)) {
        @autoreleasepool {
            NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:len freeWhenDone:NO];
            if (!data) {
                return NULL;
            }

            VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithData:data options:@{}];
            if (!handler) {
                return NULL;
            }

            NSMutableArray<VNRecognizedTextObservation *> *observations = [NSMutableArray array];
            VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] initWithCompletionHandler:^(VNRequest *req, NSError *err) {
                if (err != nil) {
                    return;
                }
                for (VNRecognizedTextObservation *obs in req.results) {
                    [observations addObject:obs];
                }
            }];

            // Accurate neural model avoids Fast-mode gibberish on dark-mode code & UI text.
            // Disable dictionary language correction: benchmarked 3.2x faster on 1440px frames
            // (9.9s -> 3.1s) while preserving code identifiers, file paths, and symbols accurately.
            request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
            request.usesLanguageCorrection = NO;
            request.minimumTextHeight = 0.008f;
            if (@available(macOS 13.0, *)) {
                request.automaticallyDetectsLanguage = YES;
            } else {
                request.recognitionLanguages = @[@"en-US"];
            }

            NSError *performError = nil;
            [handler performRequests:@[request] error:&performError];
            if (performError != nil || observations.count == 0) {
                return NULL;
            }

            // Filter low-confidence icon/status-bar noise and sort in natural reading order
            // (Vision origin is bottom-left: higher midY = higher on screen).
            NSMutableArray<NSDictionary *> *items = [NSMutableArray array];
            for (VNRecognizedTextObservation *obs in observations) {
                VNRecognizedText *candidate = [[obs topCandidates:1] firstObject];
                if (!candidate || candidate.confidence < 0.50f) {
                    continue;
                }
                NSString *trimmed = [candidate.string stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                if (trimmed.length == 0) {
                    continue;
                }
                // Skip pure-symbol icon/status-bar fragments (e.g. "•", "=", "×", "—")
                if ([trimmed rangeOfCharacterFromSet:[NSCharacterSet alphanumericCharacterSet]].location == NSNotFound) {
                    continue;
                }
                CGRect box = obs.boundingBox;
                CGFloat midY = box.origin.y + (box.size.height * 0.5);
                [items addObject:@{
                    @"text": trimmed,
                    @"x": @(box.origin.x),
                    @"midY": @(midY),
                    @"h": @(box.size.height)
                }];
            }

            if (items.count == 0) {
                return NULL;
            }

            // Strict weak ordering: sort strictly by midY descending first, then group
            // sequentially into visual rows and sort each row strictly by x ascending.
            [items sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
                double ya = [a[@"midY"] doubleValue];
                double yb = [b[@"midY"] doubleValue];
                if (ya > yb) return NSOrderedAscending;
                if (ya < yb) return NSOrderedDescending;
                double xa = [a[@"x"] doubleValue];
                double xb = [b[@"x"] doubleValue];
                if (xa < xb) return NSOrderedAscending;
                if (xa > xb) return NSOrderedDescending;
                return NSOrderedSame;
            }];

            NSMutableArray<NSMutableArray<NSDictionary *> *> *groupedRows = [NSMutableArray array];
            NSMutableArray<NSDictionary *> *currentRow = [NSMutableArray array];
            double currentY = -1.0;
            double currentH = 0.012;

            for (NSDictionary *item in items) {
                double y = [item[@"midY"] doubleValue];
                double h = [item[@"h"] doubleValue];
                double tol = MAX(0.010, MIN(currentH, h) * 0.65);

                if (currentRow.count == 0 || fabs(y - currentY) <= tol) {
                    [currentRow addObject:item];
                    if (currentRow.count == 1) {
                        currentY = y;
                        currentH = h;
                    }
                } else {
                    [groupedRows addObject:currentRow];
                    currentRow = [NSMutableArray arrayWithObject:item];
                    currentY = y;
                    currentH = h;
                }
            }
            if (currentRow.count > 0) {
                [groupedRows addObject:currentRow];
            }

            NSMutableArray<NSString *> *rows = [NSMutableArray arrayWithCapacity:groupedRows.count];
            for (NSMutableArray<NSDictionary *> *rowItems in groupedRows) {
                [rowItems sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
                    double xa = [a[@"x"] doubleValue];
                    double xb = [b[@"x"] doubleValue];
                    if (xa < xb) return NSOrderedAscending;
                    if (xa > xb) return NSOrderedDescending;
                    return NSOrderedSame;
                }];
                NSMutableArray<NSString *> *rowTexts = [NSMutableArray arrayWithCapacity:rowItems.count];
                for (NSDictionary *it in rowItems) {
                    [rowTexts addObject:it[@"text"]];
                }
                [rows addObject:[rowTexts componentsJoinedByString:@"  "]];
            }

            NSString *joined = [rows componentsJoinedByString:@"\n"];
            const char *utf8 = [joined UTF8String];
            return utf8 ? strdup(utf8) : NULL;
        }
    }
    return NULL;
}

// Runs Apple Vision OCR on PNG/JPEG image bytes and returns JSON array of text boxes
// in normalized top-left (0..1) image coordinates for fast visual click targeting.
char *hud_vision_ocr_boxes_image_bytes(const uint8_t *bytes, size_t len) {
    if (bytes == NULL || len == 0) {
        return NULL;
    }

    if (@available(macOS 10.15, *)) {
        @autoreleasepool {
            NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:len freeWhenDone:NO];
            if (!data) {
                return NULL;
            }

            VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithData:data options:@{}];
            if (!handler) {
                return NULL;
            }

            NSMutableArray<VNRecognizedTextObservation *> *observations = [NSMutableArray array];
            VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] initWithCompletionHandler:^(VNRequest *req, NSError *err) {
                if (err != nil) {
                    return;
                }
                for (VNRecognizedTextObservation *obs in req.results) {
                    [observations addObject:obs];
                }
            }];

            request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
            request.usesLanguageCorrection = NO;
            request.minimumTextHeight = 0.008f;
            if (@available(macOS 13.0, *)) {
                request.automaticallyDetectsLanguage = YES;
            } else {
                request.recognitionLanguages = @[@"en-US"];
            }

            NSError *performError = nil;
            [handler performRequests:@[request] error:&performError];
            if (performError != nil || observations.count == 0) {
                return NULL;
            }

            NSMutableArray<NSDictionary *> *out = [NSMutableArray arrayWithCapacity:observations.count];
            for (VNRecognizedTextObservation *obs in observations) {
                VNRecognizedText *candidate = [[obs topCandidates:1] firstObject];
                if (!candidate || candidate.confidence < 0.45f) {
                    continue;
                }
                NSString *trimmed = [candidate.string stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                if (trimmed.length == 0) {
                    continue;
                }
                CGRect box = obs.boundingBox;
                // Convert Vision bottom-left normalized coords -> top-left normalized coords.
                double nx = box.origin.x;
                double ny = 1.0 - (box.origin.y + box.size.height);
                double nw = box.size.width;
                double nh = box.size.height;
                [out addObject:@{
                    @"text": trimmed,
                    @"confidence": @((double)candidate.confidence),
                    @"x": @(nx),
                    @"y": @(ny),
                    @"w": @(nw),
                    @"h": @(nh)
                }];
            }

            if (out.count == 0) {
                return NULL;
            }

            NSError *jsonError = nil;
            NSData *jsonData = [NSJSONSerialization dataWithJSONObject:out options:0 error:&jsonError];
            if (!jsonData || jsonError) {
                return NULL;
            }
            NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
            const char *utf8 = [jsonStr UTF8String];
            return utf8 ? strdup(utf8) : NULL;
        }
    }
    return NULL;
}

// Returns the logical screen-point bounds (CGDisplayBounds) of the display containing (cx, cy)
// (or the main display when has_point is false) for mapping normalized OCR/VLM coordinates.
bool hud_macos_display_bounds_for_point(
    bool has_point,
    double cx,
    double cy,
    double *out_x,
    double *out_y,
    double *out_w,
    double *out_h
) {
    if (!out_x || !out_y || !out_w || !out_h) {
        return false;
    }
    CGDirectDisplayID displayId = CGMainDisplayID();
    if (has_point) {
        CGDirectDisplayID matched = 0;
        uint32_t count = 0;
        if (CGGetDisplaysWithPoint(CGPointMake(cx, cy), 1, &matched, &count) == kCGErrorSuccess && count > 0) {
            displayId = matched;
        }
    }
    CGRect bounds = CGDisplayBounds(displayId);
    if (bounds.size.width <= 0.0 || bounds.size.height <= 0.0) {
        return false;
    }
    *out_x = bounds.origin.x;
    *out_y = bounds.origin.y;
    *out_w = bounds.size.width;
    *out_h = bounds.size.height;
    return true;
}

// Helper to serialize a CGWindowList window entry into JSON with real NSRunningApplication.bundleIdentifier.
static char *hud_serialize_window_entry(
    NSString *ownerName,
    NSString *winTitle,
    int32_t pid,
    uint32_t windowId,
    int x,
    int y,
    int w,
    int h
) {
    NSRunningApplication *runningApp =
        [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)pid];
    NSString *bundleId = runningApp.bundleIdentifier ?: @"";
    NSString *effectiveAppName = (ownerName.length > 0)
        ? ownerName
        : (runningApp.localizedName ?: @"");

    NSMutableDictionary *payload = [NSMutableDictionary dictionaryWithDictionary:@{
        @"appName": effectiveAppName,
        @"windowTitle": winTitle ?: @"",
        @"pid": @(pid),
        @"x": @(x),
        @"y": @(y),
        @"width": @(w),
        @"height": @(h)
    }];
    if (windowId > 0) {
        payload[@"windowId"] = @(windowId);
    }
    if (bundleId.length > 0) {
        payload[@"bundleId"] = bundleId;
    }
    NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
    if (!jsonData) {
        return NULL;
    }
    NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
    const char *utf8 = [jsonStr UTF8String];
    return utf8 ? strdup(utf8) : NULL;
}

static bool hud_is_system_overlay_owner(NSString *ownerName) {
    if (ownerName.length == 0) {
        return true;
    }
    return [ownerName isEqualToString:@"Window Server"] ||
           [ownerName isEqualToString:@"WindowManager"] ||
           [ownerName isEqualToString:@"Control Center"] ||
           [ownerName isEqualToString:@"Notification Center"] ||
           [ownerName isEqualToString:@"Dock"] ||
           [ownerName isEqualToString:@"Wallpaper"] ||
           [ownerName isEqualToString:@"SystemUIServer"] ||
           [ownerName isEqualToString:@"ScreenSaverEngine"] ||
           [ownerName isEqualToString:@"loginwindow"] ||
           [ownerName isEqualToString:@"CoreServicesUIAgent"] ||
           [ownerName isEqualToString:@"UniversalControl"];
}

// Single-pass null-safe focused window lookup on macOS:
// - Runs entirely inside @autoreleasepool (no ObjC leaks on background poll threads).
// - Uses real NSRunningApplication.bundleIdentifier instead of bundleURL.path.
// - Falls back to the topmost normal window belonging to another app in the SAME CGWindowList
//   pass when Computer HUD itself is frontmost (eliminates double CGWindowList IPC).
char *hud_macos_focused_window(int32_t self_pid) {
    @autoreleasepool {
        NSRunningApplication *frontApp = [[NSWorkspace sharedWorkspace] frontmostApplication];
        int32_t frontPid = frontApp ? (int32_t)frontApp.processIdentifier : 0;
        NSString *frontName = frontApp.localizedName ?: @"";
        bool hudIsFront = (frontPid <= 0 || frontPid == self_pid || hud_is_system_overlay_owner(frontName));

        CFArrayRef windowList = CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID
        );
        NSDictionary *frontMatch = nil;
        NSDictionary *otherMatch = nil;

        if (windowList != NULL) {
            NSArray *windows = (__bridge_transfer NSArray *)windowList;
            for (NSDictionary *win in windows) {
                NSNumber *layer = win[(id)kCGWindowLayer];
                if (!layer || [layer intValue] != 0) {
                    continue;
                }
                NSNumber *ownerPidNum = win[(id)kCGWindowOwnerPID];
                if (!ownerPidNum) {
                    continue;
                }
                int32_t pid = [ownerPidNum intValue];
                if (pid <= 0 || pid == self_pid) {
                    continue;
                }
                NSNumber *alpha = win[(id)kCGWindowAlpha];
                if (alpha && [alpha doubleValue] <= 0.01) {
                    continue;
                }
                NSDictionary *bounds = win[(id)kCGWindowBounds];
                double w = [bounds[@"Width"] doubleValue];
                double h = [bounds[@"Height"] doubleValue];
                if (w < 120.0 || h < 80.0) {
                    continue;
                }
                NSString *ownerName = win[(id)kCGWindowOwnerName] ?: @"";
                if (hud_is_system_overlay_owner(ownerName)) {
                    continue;
                }

                if (!hudIsFront && pid == frontPid && frontMatch == nil) {
                    frontMatch = win;
                    break;
                }
                if (otherMatch == nil) {
                    otherMatch = win;
                    if (hudIsFront) {
                        break;
                    }
                }
            }
        }

        // When HUD is NOT frontmost, never fall back to a background window (`otherMatch`) if the
        // frontmost app only has a floating/modal/quick-access window (`layer != 0`, e.g. 1Password
        // Quick Access) — falling through to `frontApp` below ensures PrivacyGuard still sees it.
        NSDictionary *chosen = hudIsFront ? otherMatch : frontMatch;
        if (chosen != nil) {
            NSDictionary *bounds = chosen[(id)kCGWindowBounds];
            int32_t pid = [chosen[(id)kCGWindowOwnerPID] intValue];
            uint32_t windowId = [chosen[(id)kCGWindowNumber] unsignedIntValue];
            NSString *ownerName = chosen[(id)kCGWindowOwnerName] ?: @"";
            NSString *winTitle = chosen[(id)kCGWindowName] ?: @"";
            return hud_serialize_window_entry(
                ownerName,
                winTitle,
                pid,
                windowId,
                (int)[bounds[@"X"] doubleValue],
                (int)[bounds[@"Y"] doubleValue],
                (int)[bounds[@"Width"] doubleValue],
                (int)[bounds[@"Height"] doubleValue]
            );
        }

        if (!hudIsFront && frontApp != nil) {
            return hud_serialize_window_entry(
                frontApp.localizedName ?: @"",
                @"",
                frontPid,
                0,
                0,
                0,
                0,
                0
            );
        }

        return NULL;
    }
}

// Lightweight (<1 ms) computer-wide activity snapshot across all displays:
// Event-driven CoreAudio + CoreMediaIO observer cache for `hud_macos_computer_activity`.
// Polling CoreAudio per-process properties synchronously stalls 50-200ms whenever coreaudiod
// is busy mixing live audio, and CoreMediaIO DAL cold-boot takes ~200-400ms on first query.
// Instead, we attach push-based property listeners ONCE on a low-priority utility serial queue
// so steady-state `hud_macos_computer_activity` calls perform ZERO CoreAudio/CoreMediaIO IPCs
// (~1-4ms total, dominated only by `CGWindowListCopyWindowInfo`).
static NSLock *g_activity_lock = nil;
static dispatch_queue_t g_activity_queue = nil;
static NSMutableDictionary<NSString *, NSString *> *g_win_pid_bundle_cache = nil;
static NSMutableDictionary<NSNumber *, NSDictionary *> *g_ca_proc_state = nil;
static NSMutableDictionary<NSNumber *, AudioObjectPropertyListenerBlock> *g_ca_proc_listeners = nil;
static NSMutableDictionary<NSNumber *, NSNumber *> *g_cmio_cam_running = nil;
static NSMutableDictionary<NSNumber *, CMIOObjectPropertyListenerBlock> *g_cmio_cam_listeners = nil;

static NSString *hud_ca_derive_app_name(pid_t pid, NSString **ioBundleId) {
    NSString *bundleId = ioBundleId ? *ioBundleId : nil;
    NSRunningApplication *app =
        [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
    if (bundleId.length == 0 && app.bundleIdentifier.length > 0) {
        bundleId = app.bundleIdentifier;
        if (ioBundleId) *ioBundleId = bundleId;
    }
    NSString *appName = app.localizedName ?: @"";
    if (appName.length == 0 && bundleId.length > 0) {
        // Map helper bundle IDs (e.g. com.google.Chrome.helper) to readable app name.
        NSArray<NSString *> *parts = [bundleId componentsSeparatedByString:@"."];
        for (NSInteger pIdx = (NSInteger)parts.count - 1; pIdx >= 0; pIdx--) {
            NSString *part = parts[(NSUInteger)pIdx];
            NSString *low = part.lowercaseString;
            if (![low isEqualToString:@"helper"] && ![low isEqualToString:@"audio"] &&
                ![low isEqualToString:@"renderer"] && part.length > 0) {
                appName = part;
                break;
            }
        }
    }
    return appName;
}

static void hud_ca_update_proc_io_on_queue(AudioObjectID obj, pid_t pid, NSString *appName, NSString *bundleId) {
    UInt32 runningInput = 0;
    UInt32 sz = sizeof(runningInput);
    AudioObjectPropertyAddress inAddr = {
        'piri', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    OSStatus sIn = AudioObjectGetPropertyData(obj, &inAddr, 0, NULL, &sz, &runningInput);

    UInt32 runningOutput = 0;
    sz = sizeof(runningOutput);
    AudioObjectPropertyAddress outAddr = {
        'piro', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
    };
    OSStatus sOut = AudioObjectGetPropertyData(obj, &outAddr, 0, NULL, &sz, &runningOutput);

    NSNumber *key = @(obj);
    [g_activity_lock lock];
    if (sIn != noErr && sOut != noErr) {
        [g_ca_proc_state removeObjectForKey:key];
    } else {
        NSMutableDictionary *entry = [NSMutableDictionary dictionaryWithDictionary:@{
            @"appName": appName,
            @"pid": @(pid),
            @"isRunningInput": @(runningInput != 0),
            @"isRunningOutput": @(runningOutput != 0),
        }];
        if (bundleId.length > 0) {
            entry[@"bundleId"] = bundleId;
        }
        g_ca_proc_state[key] = entry;
    }
    [g_activity_lock unlock];
}

static void hud_ca_sync_process_list_on_queue(void) {
    @autoreleasepool {
        AudioObjectPropertyAddress listAddr = {
            'prs#', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
        };
        UInt32 dataSize = 0;
        if (!AudioObjectHasProperty(kAudioObjectSystemObject, &listAddr) ||
            AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &listAddr, 0, NULL, &dataSize) != noErr) {
            return;
        }

        NSMutableSet<NSNumber *> *currentIds = [NSMutableSet set];
        if (dataSize >= sizeof(AudioObjectID)) {
            UInt32 count = dataSize / sizeof(AudioObjectID);
            if (count > 256) count = 256;
            AudioObjectID *procIds = (AudioObjectID *)calloc(count, sizeof(AudioObjectID));
            if (procIds != NULL) {
                UInt32 outSize = count * sizeof(AudioObjectID);
                if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &listAddr, 0, NULL, &outSize, procIds) == noErr) {
                    UInt32 actual = outSize / sizeof(AudioObjectID);
                    for (UInt32 i = 0; i < actual; i++) {
                        [currentIds addObject:@(procIds[i])];
                    }
                }
                free(procIds);
            }
        }

        AudioObjectPropertyAddress inAddr = {
            'piri', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
        };
        AudioObjectPropertyAddress outAddr = {
            'piro', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
        };

        // Prune vanished CoreAudio process objects.
        NSArray<NSNumber *> *tracked = [g_ca_proc_listeners allKeys];
        for (NSNumber *key in tracked) {
            if (![currentIds containsObject:key]) {
                AudioObjectID obj = (AudioObjectID)[key unsignedIntValue];
                AudioObjectPropertyListenerBlock blk = g_ca_proc_listeners[key];
                if (blk != nil) {
                    (void)AudioObjectRemovePropertyListenerBlock(obj, &inAddr, g_activity_queue, blk);
                    (void)AudioObjectRemovePropertyListenerBlock(obj, &outAddr, g_activity_queue, blk);
                }
                [g_ca_proc_listeners removeObjectForKey:key];
                [g_activity_lock lock];
                [g_ca_proc_state removeObjectForKey:key];
                [g_activity_lock unlock];
            }
        }

        // Attach listeners and seed initial state for newly registered CoreAudio processes.
        for (NSNumber *key in currentIds) {
            if (g_ca_proc_listeners[key] != nil) continue;
            AudioObjectID obj = (AudioObjectID)[key unsignedIntValue];

            pid_t pid = 0;
            UInt32 sz = sizeof(pid);
            AudioObjectPropertyAddress pidAddr = {
                'ppid', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
            };
            if (AudioObjectGetPropertyData(obj, &pidAddr, 0, NULL, &sz, &pid) != noErr || pid <= 0) {
                continue;
            }

            NSString *bundleId = nil;
            CFStringRef cfBid = NULL;
            sz = sizeof(cfBid);
            AudioObjectPropertyAddress bidAddr = {
                'pbid', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
            };
            if (AudioObjectGetPropertyData(obj, &bidAddr, 0, NULL, &sz, &cfBid) == noErr && cfBid != NULL) {
                bundleId = (__bridge_transfer NSString *)cfBid;
            }
            NSString *appName = hud_ca_derive_app_name(pid, &bundleId);
            if (appName.length == 0) continue;

            NSString *capturedName = [appName copy];
            NSString *capturedBid = [bundleId copy] ?: @"";
            AudioObjectPropertyListenerBlock ioBlk = ^(UInt32 numAddresses, const AudioObjectPropertyAddress *addresses) {
                (void)numAddresses;
                (void)addresses;
                @autoreleasepool {
                    hud_ca_update_proc_io_on_queue(obj, pid, capturedName, capturedBid);
                }
            };
            (void)AudioObjectAddPropertyListenerBlock(obj, &inAddr, g_activity_queue, ioBlk);
            (void)AudioObjectAddPropertyListenerBlock(obj, &outAddr, g_activity_queue, ioBlk);
            g_ca_proc_listeners[key] = ioBlk;
            hud_ca_update_proc_io_on_queue(obj, pid, capturedName, capturedBid);
        }
    }
}

static void hud_cmio_update_cam_on_queue(CMIODeviceID dev) {
    CMIOObjectPropertyAddress runAddr = {
        kCMIODevicePropertyDeviceIsRunningSomewhere,
        kCMIOObjectPropertyScopeWildcard,
        kCMIOObjectPropertyElementWildcard
    };
    UInt32 isRunning = 0;
    UInt32 used = 0;
    OSStatus st = CMIOObjectGetPropertyData(dev, &runAddr, 0, NULL, sizeof(isRunning), &used, &isRunning);
    [g_activity_lock lock];
    if (st == kCMIOHardwareNoError) {
        g_cmio_cam_running[@(dev)] = @(isRunning != 0);
    } else {
        [g_cmio_cam_running removeObjectForKey:@(dev)];
    }
    [g_activity_lock unlock];
}

static void hud_cmio_sync_devices_on_queue(void) {
    @autoreleasepool {
        CMIOObjectPropertyAddress devAddr = {
            kCMIOHardwarePropertyDevices,
            kCMIOObjectPropertyScopeGlobal,
            kCMIOObjectPropertyElementMain
        };
        UInt32 dataSize = 0;
        UInt32 dataUsed = 0;
        if (CMIOObjectGetPropertyDataSize(kCMIOObjectSystemObject, &devAddr, 0, NULL, &dataSize) != kCMIOHardwareNoError) {
            return;
        }
        NSMutableSet<NSNumber *> *currentCams = [NSMutableSet set];
        if (dataSize >= sizeof(CMIODeviceID)) {
            UInt32 count = dataSize / sizeof(CMIODeviceID);
            if (count > 32) count = 32;
            CMIODeviceID *devices = (CMIODeviceID *)calloc(count, sizeof(CMIODeviceID));
            if (devices != NULL) {
                if (CMIOObjectGetPropertyData(kCMIOObjectSystemObject, &devAddr, 0, NULL, count * sizeof(CMIODeviceID), &dataUsed, devices) == kCMIOHardwareNoError) {
                    UInt32 actual = dataUsed / sizeof(CMIODeviceID);
                    for (UInt32 i = 0; i < actual; i++) {
                        [currentCams addObject:@(devices[i])];
                    }
                }
                free(devices);
            }
        }

        CMIOObjectPropertyAddress runAddr = {
            kCMIODevicePropertyDeviceIsRunningSomewhere,
            kCMIOObjectPropertyScopeWildcard,
            kCMIOObjectPropertyElementWildcard
        };
        for (NSNumber *key in [g_cmio_cam_listeners allKeys]) {
            if (![currentCams containsObject:key]) {
                CMIODeviceID dev = (CMIODeviceID)[key unsignedIntValue];
                CMIOObjectPropertyListenerBlock blk = g_cmio_cam_listeners[key];
                if (blk != nil) {
                    (void)CMIOObjectRemovePropertyListenerBlock(dev, &runAddr, g_activity_queue, blk);
                }
                [g_cmio_cam_listeners removeObjectForKey:key];
                [g_activity_lock lock];
                [g_cmio_cam_running removeObjectForKey:key];
                [g_activity_lock unlock];
            }
        }

        for (NSNumber *key in currentCams) {
            if (g_cmio_cam_listeners[key] != nil) continue;
            CMIODeviceID dev = (CMIODeviceID)[key unsignedIntValue];
            if (!CMIOObjectHasProperty(dev, &runAddr)) continue;
            CMIOObjectPropertyListenerBlock camBlk = ^(UInt32 numAddresses, const CMIOObjectPropertyAddress *addresses) {
                (void)numAddresses;
                (void)addresses;
                @autoreleasepool {
                    hud_cmio_update_cam_on_queue(dev);
                }
            };
            if (CMIOObjectAddPropertyListenerBlock(dev, &runAddr, g_activity_queue, camBlk) == kCMIOHardwareNoError) {
                g_cmio_cam_listeners[key] = camBlk;
                hud_cmio_update_cam_on_queue(dev);
            }
        }
    }
}

static void hud_ensure_activity_observers_started(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        g_activity_lock = [[NSLock alloc] init];
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0
        );
        g_activity_queue = dispatch_queue_create("com.computerhud.activity.observers", attr);
        g_win_pid_bundle_cache = [NSMutableDictionary dictionary];
        g_ca_proc_state = [NSMutableDictionary dictionary];
        g_ca_proc_listeners = [NSMutableDictionary dictionary];
        g_cmio_cam_running = [NSMutableDictionary dictionary];
        g_cmio_cam_listeners = [NSMutableDictionary dictionary];

        dispatch_async(g_activity_queue, ^{
            @autoreleasepool {
                AudioObjectPropertyAddress listAddr = {
                    'prs#', kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain
                };
                if (AudioObjectHasProperty(kAudioObjectSystemObject, &listAddr)) {
                    (void)AudioObjectAddPropertyListenerBlock(
                        kAudioObjectSystemObject,
                        &listAddr,
                        g_activity_queue,
                        ^(UInt32 numAddresses, const AudioObjectPropertyAddress *addresses) {
                            (void)numAddresses;
                            (void)addresses;
                            hud_ca_sync_process_list_on_queue();
                        }
                    );
                    hud_ca_sync_process_list_on_queue();
                }

                CMIOObjectPropertyAddress devAddr = {
                    kCMIOHardwarePropertyDevices,
                    kCMIOObjectPropertyScopeGlobal,
                    kCMIOObjectPropertyElementMain
                };
                (void)CMIOObjectAddPropertyListenerBlock(
                    kCMIOObjectSystemObject,
                    &devAddr,
                    g_activity_queue,
                    ^(UInt32 numAddresses, const CMIOObjectPropertyAddress *addresses) {
                        (void)numAddresses;
                        (void)addresses;
                        hud_cmio_sync_devices_on_queue();
                    }
                );
                hud_cmio_sync_devices_on_queue();
            }
        });
    });
}

// 1. All normal visible on-screen windows (multi-monitor aware, excluding Computer HUD).
// 2. External (non-self) processes actively using audio input (mic) or output (speakers) via
//    event-driven CoreAudio kAudioHardwarePropertyProcessObjectList (macOS 14.2+).
// 3. System camera-in-use flag via event-driven CoreMediaIO
//    kCMIODevicePropertyDeviceIsRunningSomewhere (pure metadata — never opens the camera).
char *hud_macos_computer_activity(int32_t self_pid) {
    @autoreleasepool {
        hud_ensure_activity_observers_started();

        NSMutableArray *visibleWindows = [NSMutableArray array];
        NSMutableSet<NSString *> *seenWinKeys = [NSMutableSet set];

        CFArrayRef windowList = CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID
        );
        if (windowList != NULL) {
            NSArray *windows = (__bridge_transfer NSArray *)windowList;
            for (NSDictionary *win in windows) {
                if (visibleWindows.count >= 24) break;
                NSNumber *layer = win[(id)kCGWindowLayer];
                if (!layer || [layer intValue] != 0) continue;
                NSNumber *ownerPidNum = win[(id)kCGWindowOwnerPID];
                if (!ownerPidNum) continue;
                int32_t pid = [ownerPidNum intValue];
                if (pid <= 0 || pid == self_pid) continue;
                NSNumber *alpha = win[(id)kCGWindowAlpha];
                if (alpha && [alpha doubleValue] <= 0.01) continue;
                NSDictionary *bounds = win[(id)kCGWindowBounds];
                double w = [bounds[@"Width"] doubleValue];
                double h = [bounds[@"Height"] doubleValue];
                if (w < 120.0 || h < 80.0) continue;
                NSString *ownerName = win[(id)kCGWindowOwnerName] ?: @"";
                if (ownerName.length == 0 || hud_is_system_overlay_owner(ownerName)) continue;
                NSString *winTitle = win[(id)kCGWindowName] ?: @"";

                NSString *dedupeKey = [NSString stringWithFormat:@"%d|%@", pid, winTitle];
                if ([seenWinKeys containsObject:dedupeKey]) continue;
                [seenWinKeys addObject:dedupeKey];

                // Cache `(pid|ownerName) -> bundleId` so steady-state polls avoid LaunchServices XPCs.
                NSString *cacheKey = [NSString stringWithFormat:@"%d|%@", pid, ownerName];
                [g_activity_lock lock];
                NSString *bundleId = g_win_pid_bundle_cache[cacheKey];
                [g_activity_lock unlock];
                if (bundleId == nil) {
                    NSRunningApplication *app =
                        [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)pid];
                    bundleId = app.bundleIdentifier ?: @"";
                    [g_activity_lock lock];
                    if (g_win_pid_bundle_cache.count > 256) {
                        [g_win_pid_bundle_cache removeAllObjects];
                    }
                    g_win_pid_bundle_cache[cacheKey] = bundleId;
                    [g_activity_lock unlock];
                }

                NSMutableDictionary *entry = [NSMutableDictionary dictionaryWithDictionary:@{
                    @"appName": ownerName,
                    @"windowTitle": winTitle,
                    @"pid": ownerPidNum,
                }];
                if (bundleId.length > 0) {
                    entry[@"bundleId"] = bundleId;
                }
                [visibleWindows addObject:entry];
            }
        }

        // 2 & 3. Snapshot event-driven CoreAudio active processes & CoreMediaIO camera state
        //        with ZERO Mach IPCs on the polling hot path.
        NSMutableArray *activeAudioApps = [NSMutableArray array];
        BOOL externalMicInUse = NO;
        BOOL cameraInUse = NO;
        [g_activity_lock lock];
        for (NSDictionary *proc in [g_ca_proc_state allValues]) {
            int32_t pid = [proc[@"pid"] intValue];
            if (pid <= 0 || pid == self_pid) continue;
            BOOL rIn = [proc[@"isRunningInput"] boolValue];
            BOOL rOut = [proc[@"isRunningOutput"] boolValue];
            if (!rIn && !rOut) continue;
            if (rIn) externalMicInUse = YES;
            [activeAudioApps addObject:proc];
        }
        for (NSNumber *running in [g_cmio_cam_running allValues]) {
            if ([running boolValue]) {
                cameraInUse = YES;
                break;
            }
        }
        [g_activity_lock unlock];

        NSDictionary *payload = @{
            @"visibleWindows": visibleWindows,
            @"activeAudioApps": activeAudioApps,
            @"externalMicInUse": @(externalMicInUse),
            @"cameraInUse": @(cameraInUse),
        };
        NSError *jsonErr = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&jsonErr];
        if (!jsonData || jsonErr != nil) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        if (!jsonStr) return NULL;
        return strdup([jsonStr UTF8String]);
    }
}

// Zero-copy display framebuffer capture via ScreenCaptureKit SCScreenshotManager (macOS 14+).
// When max_dim > 0, WindowServer scales the display on the GPU before transfer (e.g., 5K -> 440px
// transfers 436KB instead of 59MB — >100x less memory traffic and zero CPU BGRA->RGBA swap).
typedef struct {
    const uint8_t *data;
    size_t data_len;
    uint32_t width;
    uint32_t height;
    uint32_t orig_width;
    uint32_t orig_height;
    size_t bytes_per_row;
    bool is_bgra;
    const void *cf_data;
} HudMacosRawFrame;

@interface HUDOneShotGate : NSObject {
@public
    _Atomic bool finished;
}
@end

@implementation HUDOneShotGate
@end

static NSObject *sHudScCacheLock = nil;
static NSMutableDictionary *sHudScDisplaysById = nil;
static NSMutableDictionary *sHudScFiltersById = nil;
static NSMutableDictionary *sHudScExcludedFiltersByKey = nil;

static void hud_sc_display_reconfig_cb(
    CGDirectDisplayID display,
    CGDisplayChangeSummaryFlags flags,
    void *userInfo
) {
    (void)display;
    (void)flags;
    (void)userInfo;
    if (sHudScCacheLock == nil) {
        return;
    }
    @synchronized (sHudScCacheLock) {
        [sHudScDisplaysById removeAllObjects];
        [sHudScFiltersById removeAllObjects];
        [sHudScExcludedFiltersByKey removeAllObjects];
    }
}

static void hud_sc_cache_init_once(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        sHudScCacheLock = [[NSObject alloc] init];
        sHudScDisplaysById = [[NSMutableDictionary alloc] init];
        sHudScFiltersById = [[NSMutableDictionary alloc] init];
        sHudScExcludedFiltersByKey = [[NSMutableDictionary alloc] init];
        CGDisplayRegisterReconfigurationCallback(hud_sc_display_reconfig_cb, NULL);
    });
}

bool hud_macos_capture_display_bgra_excluding(
    bool has_point,
    double cx,
    double cy,
    uint32_t max_dim,
    const uint32_t *excluded_window_ids,
    size_t excluded_count,
    HudMacosRawFrame *out_frame
) {
    if (out_frame == NULL) {
        return false;
    }
    memset(out_frame, 0, sizeof(HudMacosRawFrame));

    if (@available(macOS 14.0, *)) {
        @autoreleasepool {
            hud_sc_cache_init_once();

            CGDirectDisplayID targetDisplayId = CGMainDisplayID();
            if (has_point) {
                CGDirectDisplayID matched = 0;
                uint32_t count = 0;
                if (CGGetDisplaysWithPoint(CGPointMake(cx, cy), 1, &matched, &count) == kCGErrorSuccess && count > 0) {
                    targetDisplayId = matched;
                }
            }

            // Deduplicate and sort excluded window IDs into a compact stack buffer so the
            // cache key is deterministic regardless of Z-order jitter.
            uint32_t sortedExcluded[64];
            size_t uniqueExcludedCount = 0;
            if (excluded_window_ids != NULL && excluded_count > 0) {
                for (size_t i = 0; i < excluded_count && uniqueExcludedCount < 64; i++) {
                    uint32_t wid = excluded_window_ids[i];
                    if (wid == 0) {
                        continue;
                    }
                    bool dup = false;
                    for (size_t j = 0; j < uniqueExcludedCount; j++) {
                        if (sortedExcluded[j] == wid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        sortedExcluded[uniqueExcludedCount++] = wid;
                    }
                }
                for (size_t i = 1; i < uniqueExcludedCount; i++) {
                    uint32_t key = sortedExcluded[i];
                    size_t j = i;
                    while (j > 0 && sortedExcluded[j - 1] > key) {
                        sortedExcluded[j] = sortedExcluded[j - 1];
                        j--;
                    }
                    sortedExcluded[j] = key;
                }
            }

            NSString *excludedCacheKey = nil;
            if (uniqueExcludedCount > 0) {
                NSMutableString *keyBuf = [NSMutableString stringWithFormat:@"%u:", targetDisplayId];
                for (size_t i = 0; i < uniqueExcludedCount; i++) {
                    if (i > 0) {
                        [keyBuf appendString:@","];
                    }
                    [keyBuf appendFormat:@"%u", sortedExcluded[i]];
                }
                excludedCacheKey = keyBuf;
            }

            CGImageRef image = NULL;
            size_t nativeW = 0;
            size_t nativeH = 0;
            for (int attempt = 0; attempt < 2; attempt++) {
                SCDisplay *chosenDisplay = nil;
                SCContentFilter *filter = nil;
                bool usedCache = false;

                if (attempt == 0) {
                    @synchronized (sHudScCacheLock) {
                        chosenDisplay = sHudScDisplaysById[@(targetDisplayId)];
                        if (excludedCacheKey != nil) {
                            filter = sHudScExcludedFiltersByKey[excludedCacheKey];
                        } else {
                            filter = sHudScFiltersById[@(targetDisplayId)];
                        }
                    }
                    if (chosenDisplay != nil && filter != nil) {
                        usedCache = true;
                    }
                }

                if (!usedCache) {
                    HUDOneShotGate *contentGate = [[HUDOneShotGate alloc] init];
                    __block NSArray<SCDisplay *> *allDisplays = nil;
                    __block NSArray<SCWindow *> *allWindows = nil;
                    dispatch_semaphore_t contentSem = dispatch_semaphore_create(0);
                    [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                               onScreenWindowsOnly:YES
                                                                 completionHandler:^(SCShareableContent * _Nullable content, NSError * _Nullable error) {
                        if (error == nil && content != nil && content.displays.count > 0) {
                            if (!atomic_exchange(&contentGate->finished, true)) {
                                allDisplays = [content.displays copy];
                                if (uniqueExcludedCount > 0 && content.windows != nil) {
                                    allWindows = [content.windows copy];
                                }
                                dispatch_semaphore_signal(contentSem);
                            }
                        } else {
                            if (!atomic_exchange(&contentGate->finished, true)) {
                                dispatch_semaphore_signal(contentSem);
                            }
                        }
                    }];

                    if (dispatch_semaphore_wait(contentSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3 * NSEC_PER_SEC))) != 0) {
                        atomic_store(&contentGate->finished, true);
                        return false;
                    }
                    if (allDisplays == nil || allDisplays.count == 0) {
                        return false;
                    }

                    // Construct SCContentFilter instances outside `sHudScCacheLock` so
                    // `CGDisplayRegisterReconfigurationCallback` on the main thread can never
                    // encounter lock inversion against ScreenCaptureKit initialization.
                    NSMutableDictionary *nextDisplays = [[NSMutableDictionary alloc] initWithCapacity:allDisplays.count];
                    NSMutableDictionary *nextFilters = [[NSMutableDictionary alloc] initWithCapacity:allDisplays.count];
                    for (SCDisplay *d in allDisplays) {
                        SCContentFilter *f = [[SCContentFilter alloc] initWithDisplay:d excludingWindows:@[]];
                        if (f != nil) {
                            nextDisplays[@(d.displayID)] = d;
                            nextFilters[@(d.displayID)] = f;
                        }
                        if (d.displayID == targetDisplayId) {
                            chosenDisplay = d;
                            if (excludedCacheKey == nil) {
                                filter = f;
                            }
                        }
                    }
                    if (chosenDisplay == nil) {
                        chosenDisplay = allDisplays.firstObject;
                        if (excludedCacheKey == nil && chosenDisplay != nil) {
                            filter = nextFilters[@(chosenDisplay.displayID)];
                        }
                    }

                    if (excludedCacheKey != nil && chosenDisplay != nil) {
                        NSMutableArray<SCWindow *> *excludedScWindows = [NSMutableArray arrayWithCapacity:uniqueExcludedCount];
                        for (SCWindow *w in allWindows) {
                            uint32_t wid = (uint32_t)w.windowID;
                            for (size_t i = 0; i < uniqueExcludedCount; i++) {
                                if (sortedExcluded[i] == wid) {
                                    [excludedScWindows addObject:w];
                                    break;
                                }
                            }
                        }
                        filter = [[SCContentFilter alloc] initWithDisplay:chosenDisplay
                                                         excludingWindows:excludedScWindows];
                    }

                    @synchronized (sHudScCacheLock) {
                        [sHudScDisplaysById setDictionary:nextDisplays];
                        [sHudScFiltersById setDictionary:nextFilters];
                        if (excludedCacheKey != nil && filter != nil) {
                            if (sHudScExcludedFiltersByKey.count >= 8) {
                                [sHudScExcludedFiltersByKey removeAllObjects];
                            }
                            sHudScExcludedFiltersByKey[excludedCacheKey] = filter;
                        }
                    }
                }

                if (chosenDisplay == nil || filter == nil) {
                    return false;
                }

                nativeW = (size_t)chosenDisplay.width;
                nativeH = (size_t)chosenDisplay.height;
                CGDisplayModeRef mode = CGDisplayCopyDisplayMode(chosenDisplay.displayID);
                if (mode != NULL) {
                    size_t pw = CGDisplayModeGetPixelWidth(mode);
                    size_t ph = CGDisplayModeGetPixelHeight(mode);
                    if (pw > 0 && ph > 0) {
                        nativeW = pw;
                        nativeH = ph;
                    }
                    CGDisplayModeRelease(mode);
                }
                if (nativeW == 0 || nativeH == 0) {
                    return false;
                }

                size_t targetW = nativeW;
                size_t targetH = nativeH;
                if (max_dim > 0 && (nativeW > (size_t)max_dim || nativeH > (size_t)max_dim)) {
                    if (nativeW >= nativeH) {
                        targetW = (size_t)max_dim;
                        targetH = (size_t)((nativeH * (size_t)max_dim + nativeW / 2) / nativeW);
                    } else {
                        targetH = (size_t)max_dim;
                        targetW = (size_t)((nativeW * (size_t)max_dim + nativeH / 2) / nativeH);
                    }
                    if (targetW < 1) targetW = 1;
                    if (targetH < 1) targetH = 1;
                }

                SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
                cfg.width = targetW;
                cfg.height = targetH;
                cfg.showsCursor = NO;

                HUDOneShotGate *capGate = [[HUDOneShotGate alloc] init];
                __block CGImageRef capturedImage = NULL;
                dispatch_semaphore_t capSem = dispatch_semaphore_create(0);
                [SCScreenshotManager captureImageWithFilter:filter
                                              configuration:cfg
                                          completionHandler:^(CGImageRef _Nullable img, NSError * _Nullable error) {
                    bool shouldSignal = false;
                    @synchronized (capGate) {
                        if (!capGate->finished) {
                            capGate->finished = true;
                            if (error == nil && img != NULL) {
                                CGImageRetain(img);
                                capturedImage = img;
                            }
                            shouldSignal = true;
                        }
                    }
                    if (shouldSignal) {
                        dispatch_semaphore_signal(capSem);
                    }
                }];

                if (dispatch_semaphore_wait(capSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3 * NSEC_PER_SEC))) != 0) {
                    CGImageRef timedOutImage = NULL;
                    @synchronized (capGate) {
                        if (!capGate->finished) {
                            capGate->finished = true;
                        } else {
                            timedOutImage = capturedImage;
                            capturedImage = NULL;
                        }
                    }
                    if (timedOutImage != NULL) {
                        CGImageRelease(timedOutImage);
                    }
                    return false;
                }

                @synchronized (capGate) {
                    image = capturedImage;
                    capturedImage = NULL;
                }
                if (image != NULL) {
                    break;
                }
                if (usedCache) {
                    // Stale cached SCContentFilter (e.g. after display wake); refresh once.
                    @synchronized (sHudScCacheLock) {
                        [sHudScDisplaysById removeAllObjects];
                        [sHudScFiltersById removeAllObjects];
                        [sHudScExcludedFiltersByKey removeAllObjects];
                    }
                    continue;
                }
                return false;
            }
            if (image == NULL) {
                return false;
            }

            size_t bpc = CGImageGetBitsPerComponent(image);
            size_t bpp = CGImageGetBitsPerPixel(image);
            CGBitmapInfo bi = CGImageGetBitmapInfo(image);
            CGBitmapInfo byteOrder = bi & kCGBitmapByteOrderMask;
            CGImageAlphaInfo alphaInfo = bi & kCGBitmapAlphaInfoMask;

            if (bpc != 8 || bpp != 32 || (bi & kCGBitmapFloatComponents) != 0) {
                CGImageRelease(image);
                return false;
            }

            bool isBgra = false;
            if (byteOrder == kCGBitmapByteOrder32Little &&
                (alphaInfo == kCGImageAlphaPremultipliedFirst ||
                 alphaInfo == kCGImageAlphaFirst ||
                 alphaInfo == kCGImageAlphaNoneSkipFirst)) {
                isBgra = true;
            } else if ((byteOrder == kCGBitmapByteOrder32Big || byteOrder == kCGBitmapByteOrderDefault) &&
                       (alphaInfo == kCGImageAlphaPremultipliedLast ||
                        alphaInfo == kCGImageAlphaLast ||
                        alphaInfo == kCGImageAlphaNoneSkipLast)) {
                isBgra = false;
            } else {
                CGImageRelease(image);
                return false;
            }

            size_t w = CGImageGetWidth(image);
            size_t h = CGImageGetHeight(image);
            size_t bpr = CGImageGetBytesPerRow(image);
            if (w == 0 || h == 0 || w > UINT32_MAX || h > UINT32_MAX || bpr < w * 4) {
                CGImageRelease(image);
                return false;
            }

            CGDataProviderRef provider = CGImageGetDataProvider(image);
            CFDataRef cfData = provider ? CGDataProviderCopyData(provider) : NULL;
            CGImageRelease(image);
            if (cfData == NULL) {
                return false;
            }

            CFIndex len = CFDataGetLength(cfData);
            if (len <= 0 || (size_t)len < bpr * h) {
                CFRelease(cfData);
                return false;
            }

            out_frame->data = CFDataGetBytePtr(cfData);
            out_frame->data_len = (size_t)len;
            out_frame->width = (uint32_t)w;
            out_frame->height = (uint32_t)h;
            out_frame->orig_width = (uint32_t)MIN(nativeW, (size_t)UINT32_MAX);
            out_frame->orig_height = (uint32_t)MIN(nativeH, (size_t)UINT32_MAX);
            out_frame->bytes_per_row = bpr;
            out_frame->is_bgra = isBgra;
            out_frame->cf_data = (const void *)cfData;
            return true;
        }
    }
    return false;
}

bool hud_macos_capture_display_bgra(
    bool has_point,
    double cx,
    double cy,
    uint32_t max_dim,
    HudMacosRawFrame *out_frame
) {
    return hud_macos_capture_display_bgra_excluding(
        has_point,
        cx,
        cy,
        max_dim,
        NULL,
        0,
        out_frame
    );
}

void hud_macos_free_bgra_frame(const void *cf_data) {
    if (cf_data != NULL) {
        CFRelease((CFDataRef)cf_data);
    }
}

char *hud_macos_list_app_windows(const char *owner_substring) {
    @autoreleasepool {
        NSString *filter = nil;
        if (owner_substring != NULL && owner_substring[0] != '\0') {
            filter = [[NSString stringWithUTF8String:owner_substring] lowercaseString];
        }
        CFArrayRef list = CGWindowListCopyWindowInfo(kCGWindowListOptionAll, kCGNullWindowID);
        if (list == NULL) {
            return NULL;
        }
        NSArray<NSDictionary *> *windows = (__bridge_transfer NSArray<NSDictionary *> *)list;
        NSMutableArray<NSDictionary *> *out = [NSMutableArray array];
        for (NSDictionary *win in windows) {
            NSString *owner = win[(id)kCGWindowOwnerName] ?: @"";
            if (filter.length > 0 && [[owner lowercaseString] rangeOfString:filter].location == NSNotFound) {
                continue;
            }
            NSNumber *winIdNum = win[(id)kCGWindowNumber];
            NSNumber *pidNum = win[(id)kCGWindowOwnerPID];
            NSNumber *layerNum = win[(id)kCGWindowLayer];
            NSNumber *onscreenNum = win[(id)kCGWindowIsOnscreen];
            NSString *title = win[(id)kCGWindowName] ?: @"";
            NSDictionary *bounds = win[(id)kCGWindowBounds];
            double bx = [bounds[@"X"] doubleValue];
            double by = [bounds[@"Y"] doubleValue];
            double bw = [bounds[@"Width"] doubleValue];
            double bh = [bounds[@"Height"] doubleValue];
            if (bw < 60.0 || bh < 30.0) {
                continue;
            }
            [out addObject:@{
                @"windowId": winIdNum ?: @0,
                @"pid": pidNum ?: @0,
                @"ownerName": owner,
                @"title": title,
                @"layer": layerNum ?: @0,
                @"onscreen": @([onscreenNum boolValue]),
                @"x": @(bx),
                @"y": @(by),
                @"width": @(bw),
                @"height": @(bh)
            }];
        }
        NSError *jsonError = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:out options:0 error:&jsonError];
        if (!jsonData || jsonError) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

/// Single-pass on-screen visible window listing via ONE `CGWindowListCopyWindowInfo` call (~1–3 ms).
/// Replaces `xcap::Window::all()` + per-property getters, which called `CGWindowListCopyWindowInfo`
/// ~10 times per window (O(N²) WindowServer IPCs, ~500–1,600 ms per call).
char *hud_macos_list_visible_windows(int32_t self_pid) {
    @autoreleasepool {
        CFArrayRef list = CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID
        );
        if (list == NULL) {
            return NULL;
        }
        NSArray<NSDictionary *> *windows = (__bridge_transfer NSArray<NSDictionary *> *)list;
        pid_t frontPid = [[NSWorkspace sharedWorkspace] frontmostApplication].processIdentifier;
        NSMutableDictionary<NSNumber *, NSString *> *pidBundleCache = [NSMutableDictionary dictionary];
        NSMutableArray<NSDictionary *> *out = [NSMutableArray arrayWithCapacity:windows.count];

        for (NSDictionary *win in windows) {
            NSNumber *sharingNum = win[(id)kCGWindowSharingState];
            if (sharingNum != nil && [sharingNum intValue] == 0) {
                continue;
            }
            NSNumber *onscreenNum = win[(id)kCGWindowIsOnscreen];
            if (onscreenNum != nil && ![onscreenNum boolValue]) {
                continue;
            }
            NSNumber *pidNum = win[(id)kCGWindowOwnerPID];
            int32_t pid = pidNum ? [pidNum intValue] : 0;
            if (pid <= 0 || (self_pid > 0 && pid == self_pid)) {
                continue;
            }
            NSString *owner = win[(id)kCGWindowOwnerName] ?: @"";
            NSString *title = win[(id)kCGWindowName] ?: @"";
            if ([title isEqualToString:@"StatusIndicator"] && [owner isEqualToString:@"Window Server"]) {
                continue;
            }
            NSDictionary *bounds = win[(id)kCGWindowBounds];
            double bx = [bounds[@"X"] doubleValue];
            double by = [bounds[@"Y"] doubleValue];
            double bw = [bounds[@"Width"] doubleValue];
            double bh = [bounds[@"Height"] doubleValue];
            if (bw < 80.0 || bh < 80.0) {
                continue;
            }
            NSNumber *winIdNum = win[(id)kCGWindowNumber];
            uint32_t windowId = winIdNum ? [winIdNum unsignedIntValue] : 0;
            if (windowId == 0) {
                continue;
            }

            NSString *bundleId = pidBundleCache[pidNum];
            if (bundleId == nil) {
                NSRunningApplication *app =
                    [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)pid];
                bundleId = app.bundleIdentifier ?: @"";
                pidBundleCache[pidNum] = bundleId;
            }

            NSMutableDictionary *entry = [NSMutableDictionary dictionaryWithDictionary:@{
                @"windowId": @(windowId),
                @"pid": @(pid),
                @"appName": owner,
                @"windowTitle": title,
                @"x": @((int)llround(bx)),
                @"y": @((int)llround(by)),
                @"width": @((uint32_t)llround(bw)),
                @"height": @((uint32_t)llround(bh)),
                @"isFrontmostApp": (frontPid > 0 && pid == (int32_t)frontPid) ? @YES : @NO
            }];
            if (bundleId.length > 0) {
                entry[@"bundleId"] = bundleId;
            }
            [out addObject:entry];
        }

        NSError *jsonError = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:out options:0 error:&jsonError];
        if (!jsonData || jsonError) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

bool hud_macos_capture_window_bgra(
    uint32_t window_id,
    uint32_t max_dim,
    HudMacosRawFrame *out_frame
) {
    if (window_id == 0 || out_frame == NULL || !CGPreflightScreenCaptureAccess()) {
        return false;
    }
    memset(out_frame, 0, sizeof(*out_frame));

    if (@available(macOS 14.0, *)) {
        @autoreleasepool {
            __block SCWindow *targetWindow = nil;
            HUDOneShotGate *contentGate = [[HUDOneShotGate alloc] init];
            dispatch_semaphore_t contentSem = dispatch_semaphore_create(0);
            [SCShareableContent getShareableContentExcludingDesktopWindows:YES
                                                       onScreenWindowsOnly:NO
                                                         completionHandler:^(SCShareableContent * _Nullable content, NSError * _Nullable error) {
                bool shouldSignal = false;
                @synchronized (contentGate) {
                    if (!contentGate->finished) {
                        contentGate->finished = true;
                        if (error == nil && content != nil) {
                            for (SCWindow *w in content.windows) {
                                if ((uint32_t)w.windowID == window_id) {
                                    targetWindow = w;
                                    break;
                                }
                            }
                        }
                        shouldSignal = true;
                    }
                }
                if (shouldSignal) {
                    dispatch_semaphore_signal(contentSem);
                }
            }];
            if (dispatch_semaphore_wait(contentSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2 * NSEC_PER_SEC))) != 0) {
                @synchronized (contentGate) {
                    contentGate->finished = true;
                }
                return false;
            }
            SCWindow *win = nil;
            @synchronized (contentGate) {
                win = targetWindow;
            }
            if (win == nil) {
                return false;
            }

            CGRect frame = win.frame;
            if (frame.size.width < 16.0 || frame.size.height < 16.0) {
                return false;
            }
            size_t nativeW = (size_t)llround(frame.size.width * 2.0);
            size_t nativeH = (size_t)llround(frame.size.height * 2.0);
            if (nativeW < 1) nativeW = 1;
            if (nativeH < 1) nativeH = 1;

            size_t targetW = nativeW;
            size_t targetH = nativeH;
            if (max_dim > 0 && (nativeW > (size_t)max_dim || nativeH > (size_t)max_dim)) {
                if (nativeW >= nativeH) {
                    targetW = (size_t)max_dim;
                    targetH = (size_t)((nativeH * (size_t)max_dim + nativeW / 2) / nativeW);
                } else {
                    targetH = (size_t)max_dim;
                    targetW = (size_t)((nativeW * (size_t)max_dim + nativeH / 2) / nativeH);
                }
                if (targetW < 1) targetW = 1;
                if (targetH < 1) targetH = 1;
            }

            SCContentFilter *filter = [[SCContentFilter alloc] initWithDesktopIndependentWindow:win];
            SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
            cfg.width = targetW;
            cfg.height = targetH;
            cfg.showsCursor = NO;

            HUDOneShotGate *capGate = [[HUDOneShotGate alloc] init];
            __block CGImageRef capturedImage = NULL;
            dispatch_semaphore_t capSem = dispatch_semaphore_create(0);
            [SCScreenshotManager captureImageWithFilter:filter
                                          configuration:cfg
                                      completionHandler:^(CGImageRef _Nullable img, NSError * _Nullable error) {
                bool shouldSignal = false;
                @synchronized (capGate) {
                    if (!capGate->finished) {
                        capGate->finished = true;
                        if (error == nil && img != NULL) {
                            CGImageRetain(img);
                            capturedImage = img;
                        }
                        shouldSignal = true;
                    }
                }
                if (shouldSignal) {
                    dispatch_semaphore_signal(capSem);
                }
            }];
            if (dispatch_semaphore_wait(capSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3 * NSEC_PER_SEC))) != 0) {
                CGImageRef timedOutImage = NULL;
                @synchronized (capGate) {
                    if (!capGate->finished) {
                        capGate->finished = true;
                    } else {
                        timedOutImage = capturedImage;
                        capturedImage = NULL;
                    }
                }
                if (timedOutImage != NULL) {
                    CGImageRelease(timedOutImage);
                }
                return false;
            }

            CGImageRef image = NULL;
            @synchronized (capGate) {
                image = capturedImage;
                capturedImage = NULL;
            }
            if (image == NULL) {
                return false;
            }

            size_t bpc = CGImageGetBitsPerComponent(image);
            size_t bpp = CGImageGetBitsPerPixel(image);
            CGBitmapInfo bi = CGImageGetBitmapInfo(image);
            CGBitmapInfo byteOrder = bi & kCGBitmapByteOrderMask;
            CGImageAlphaInfo alphaInfo = bi & kCGBitmapAlphaInfoMask;
            if (bpc != 8 || bpp != 32 || (bi & kCGBitmapFloatComponents) != 0) {
                CGImageRelease(image);
                return false;
            }
            bool isBgra = false;
            if (byteOrder == kCGBitmapByteOrder32Little &&
                (alphaInfo == kCGImageAlphaPremultipliedFirst ||
                 alphaInfo == kCGImageAlphaFirst ||
                 alphaInfo == kCGImageAlphaNoneSkipFirst)) {
                isBgra = true;
            } else if ((byteOrder == kCGBitmapByteOrder32Big || byteOrder == kCGBitmapByteOrderDefault) &&
                       (alphaInfo == kCGImageAlphaPremultipliedLast ||
                        alphaInfo == kCGImageAlphaLast ||
                        alphaInfo == kCGImageAlphaNoneSkipLast)) {
                isBgra = false;
            } else {
                CGImageRelease(image);
                return false;
            }

            size_t w = CGImageGetWidth(image);
            size_t h = CGImageGetHeight(image);
            size_t bpr = CGImageGetBytesPerRow(image);
            if (w == 0 || h == 0 || w > UINT32_MAX || h > UINT32_MAX || bpr < w * 4) {
                CGImageRelease(image);
                return false;
            }

            CGDataProviderRef provider = CGImageGetDataProvider(image);
            CFDataRef cfData = provider ? CGDataProviderCopyData(provider) : NULL;
            CGImageRelease(image);
            if (cfData == NULL) {
                return false;
            }

            CFIndex len = CFDataGetLength(cfData);
            if (len <= 0 || (size_t)len < bpr * h) {
                CFRelease(cfData);
                return false;
            }

            out_frame->data = CFDataGetBytePtr(cfData);
            out_frame->data_len = (size_t)len;
            out_frame->width = (uint32_t)w;
            out_frame->height = (uint32_t)h;
            out_frame->orig_width = (uint32_t)MIN(nativeW, (size_t)UINT32_MAX);
            out_frame->orig_height = (uint32_t)MIN(nativeH, (size_t)UINT32_MAX);
            out_frame->bytes_per_row = bpr;
            out_frame->is_bgra = isBgra;
            out_frame->cf_data = (const void *)cfData;
            return true;
        }
    }
    return false;
}

static uint8_t *hud_macos_encode_cgimage_jpeg(
    CGImageRef img,
    float quality,
    size_t *out_len
) {
    CFMutableDataRef outData = CFDataCreateMutable(kCFAllocatorDefault, 0);
    if (outData == NULL) {
        return NULL;
    }

    CGImageDestinationRef dest =
        CGImageDestinationCreateWithData(outData, CFSTR("public.jpeg"), 1, NULL);
    if (dest == NULL) {
        CFRelease(outData);
        return NULL;
    }

    float clampedQ = fmaxf(0.1f, fminf(1.0f, quality));
    NSDictionary *opts = @{
        (__bridge id)kCGImageDestinationLossyCompressionQuality : @(clampedQ)
    };
    CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)opts);
    bool ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);

    if (!ok) {
        CFRelease(outData);
        return NULL;
    }

    CFIndex len = CFDataGetLength(outData);
    if (len <= 0) {
        CFRelease(outData);
        return NULL;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)len);
    if (buf == NULL) {
        CFRelease(outData);
        return NULL;
    }
    memcpy(buf, CFDataGetBytePtr(outData), (size_t)len);
    CFRelease(outData);
    *out_len = (size_t)len;
    return buf;
}

// Hardware-accelerated JPEG encoding via Apple ImageIO (CGImageDestination).
uint8_t *hud_macos_encode_rgb_jpeg(
    const uint8_t *rgb,
    uint32_t width,
    uint32_t height,
    float quality,
    size_t *out_len
) {
    if (rgb == NULL || width == 0 || height == 0 || out_len == NULL) {
        return NULL;
    }
    *out_len = 0;

    @autoreleasepool {
        size_t rowBytes = (size_t)width * 3;
        size_t totalBytes = rowBytes * (size_t)height;
        CGDataProviderRef provider = CGDataProviderCreateWithData(NULL, rgb, totalBytes, NULL);
        if (provider == NULL) {
            return NULL;
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        if (cs == NULL) {
            CGDataProviderRelease(provider);
            return NULL;
        }

        CGImageRef img = CGImageCreate(
            (size_t)width,
            (size_t)height,
            8,
            24,
            rowBytes,
            cs,
            kCGBitmapByteOrderDefault | kCGImageAlphaNone,
            provider,
            NULL,
            false,
            kCGRenderingIntentDefault
        );
        CGColorSpaceRelease(cs);
        CGDataProviderRelease(provider);
        if (img == NULL) {
            return NULL;
        }

        uint8_t *buf = hud_macos_encode_cgimage_jpeg(img, quality, out_len);
        CGImageRelease(img);
        return buf;
    }
}

// Zero-copy hardware-accelerated JPEG encoding directly from strided 32-bit BGRA or RGBA buffers.
uint8_t *hud_macos_encode_strided_rgba_jpeg(
    const uint8_t *pixels,
    uint32_t width,
    uint32_t height,
    size_t bytes_per_row,
    bool is_bgra,
    float quality,
    size_t *out_len
) {
    if (pixels == NULL || width == 0 || height == 0 || out_len == NULL) {
        return NULL;
    }
    size_t minRow = (size_t)width * 4;
    if (bytes_per_row < minRow) {
        return NULL;
    }
    *out_len = 0;

    @autoreleasepool {
        size_t totalBytes = bytes_per_row * (size_t)height;
        CGDataProviderRef provider = CGDataProviderCreateWithData(NULL, pixels, totalBytes, NULL);
        if (provider == NULL) {
            return NULL;
        }
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        if (cs == NULL) {
            CGDataProviderRelease(provider);
            return NULL;
        }

        CGBitmapInfo bitmapInfo = is_bgra
            ? (kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst)
            : (kCGBitmapByteOrder32Big | kCGImageAlphaNoneSkipLast);

        CGImageRef img = CGImageCreate(
            (size_t)width,
            (size_t)height,
            8,
            32,
            bytes_per_row,
            cs,
            bitmapInfo,
            provider,
            NULL,
            false,
            kCGRenderingIntentDefault
        );
        CGColorSpaceRelease(cs);
        CGDataProviderRelease(provider);
        if (img == NULL) {
            return NULL;
        }

        uint8_t *buf = hud_macos_encode_cgimage_jpeg(img, quality, out_len);
        CGImageRelease(img);
        return buf;
    }
}

static NSString *axValueToNSString(CFTypeRef value) {
    if (value == NULL) {
        return nil;
    }
    CFTypeID tid = CFGetTypeID(value);
    if (tid == CFStringGetTypeID()) {
        return [(__bridge NSString *)value copy];
    }
    if (tid == CFURLGetTypeID()) {
        return [[(__bridge NSURL *)value absoluteString] copy];
    }
    return nil;
}

static NSString *copyAXStringAttr(AXUIElementRef element, CFStringRef attr) {
    CFTypeRef value = NULL;
    if (AXUIElementCopyAttributeValue(element, attr, &value) == kAXErrorSuccess && value != NULL) {
        NSString *result = axValueToNSString(value);
        CFRelease(value);
        return result;
    }
    return nil;
}

static bool hud_ax_is_secure_role_subrole(NSString *role, NSString *subrole) {
    if (role != nil &&
        ([role isEqualToString:@"AXSecureTextField"] ||
         [role isEqualToString:@"AXPasswordField"])) {
        return true;
    }
    if (subrole != nil &&
        ([subrole isEqualToString:@"AXSecureTextField"] ||
         [subrole isEqualToString:@"AXPasswordField"])) {
        return true;
    }
    return false;
}

static bool hud_ax_is_secure_element(AXUIElementRef element) {
    if (!element) {
        return false;
    }
    NSString *role = copyAXStringAttr(element, kAXRoleAttribute);
    NSString *subrole = copyAXStringAttr(element, kAXSubroleAttribute);
    return hud_ax_is_secure_role_subrole(role, subrole);
}

static void walkAXElement(
    AXUIElementRef element,
    NSMutableArray<NSString *> *chunks,
    NSMutableSet<NSString *> *seen,
    NSString *__strong *foundUrl,
    int depth,
    int maxDepth,
    int *visitedNodes,
    int maxNodes,
    NSUInteger *totalChars,
    NSUInteger maxChars,
    CFAbsoluteTime deadline
) {
    if (!element || CFGetTypeID(element) != AXUIElementGetTypeID() ||
        depth > maxDepth || *visitedNodes >= maxNodes || *totalChars >= maxChars) {
        return;
    }
    double remaining = deadline - CFAbsoluteTimeGetCurrent();
    if (remaining <= 0.0) {
        return;
    }
    // AXUIElementSetMessagingTimeout is per-element (not inherited by children), so bound
    // every child node to the remaining walk budget instead of macOS's 6.0s default.
    AXUIElementSetMessagingTimeout(element, (float)fmax(0.05, fmin(0.25, remaining)));
    (*visitedNodes)++;

    // Batch attribute lookups into a single Mach IPC round-trip per node (~5x faster),
    // including Role + Subrole so secure password fields are skipped with zero extra IPC.
    static CFArrayRef s_attrsWithUrl = NULL;
    static CFArrayRef s_attrsWithoutUrl = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        CFStringRef withUrl[8] = {
            kAXRoleAttribute,
            kAXSubroleAttribute,
            kAXValueAttribute,
            kAXTitleAttribute,
            kAXDescriptionAttribute,
            kAXChildrenAttribute,
            kAXDocumentAttribute,
            CFSTR("AXURL")
        };
        CFStringRef withoutUrl[6] = {
            kAXRoleAttribute,
            kAXSubroleAttribute,
            kAXValueAttribute,
            kAXTitleAttribute,
            kAXDescriptionAttribute,
            kAXChildrenAttribute
        };
        s_attrsWithUrl = CFArrayCreate(kCFAllocatorDefault, (const void **)withUrl, 8, &kCFTypeArrayCallBacks);
        s_attrsWithoutUrl = CFArrayCreate(kCFAllocatorDefault, (const void **)withoutUrl, 6, &kCFTypeArrayCallBacks);
    });

    bool needUrl = (*foundUrl == nil);
    CFArrayRef queryAttrs = needUrl ? s_attrsWithUrl : s_attrsWithoutUrl;
    CFArrayRef values = NULL;
    AXError err = AXUIElementCopyMultipleAttributeValues(element, queryAttrs, 0, &values);
    if (err != kAXErrorSuccess || values == NULL) {
        return;
    }

    CFIndex count = CFArrayGetCount(values);
    if (count >= 2) {
        NSString *role = axValueToNSString(CFArrayGetValueAtIndex(values, 0));
        NSString *subrole = axValueToNSString(CFArrayGetValueAtIndex(values, 1));
        if (hud_ax_is_secure_role_subrole(role, subrole)) {
            CFRelease(values);
            return;
        }
    }

    if (needUrl && count >= 8) {
        NSString *doc = axValueToNSString(CFArrayGetValueAtIndex(values, 6));
        if (doc.length > 0 && ([doc hasPrefix:@"http://"] || [doc hasPrefix:@"https://"])) {
            *foundUrl = doc;
        } else {
            NSString *urlAttr = axValueToNSString(CFArrayGetValueAtIndex(values, 7));
            if (urlAttr.length > 0 && ([urlAttr hasPrefix:@"http://"] || [urlAttr hasPrefix:@"https://"])) {
                *foundUrl = urlAttr;
            }
        }
    }

    NSCharacterSet *ws = [NSCharacterSet whitespaceAndNewlineCharacterSet];
    for (CFIndex i = 2; i < 5 && i < count; i++) {
        if (*totalChars >= maxChars) break;
        NSString *val = axValueToNSString(CFArrayGetValueAtIndex(values, i));
        if (val.length > 0) {
            NSString *trimmed = [val stringByTrimmingCharactersInSet:ws];
            if (trimmed.length >= 2 && trimmed.length <= 2000 && ![seen containsObject:trimmed]) {
                if (*foundUrl == nil && ([trimmed hasPrefix:@"http://"] || [trimmed hasPrefix:@"https://"])) {
                    *foundUrl = trimmed;
                }
                [seen addObject:trimmed];
                [chunks addObject:trimmed];
                *totalChars += trimmed.length + 1;
            }
        }
    }

    if (count >= 6) {
        CFTypeRef childrenRef = CFArrayGetValueAtIndex(values, 5);
        if (childrenRef != NULL && CFGetTypeID(childrenRef) == CFArrayGetTypeID()) {
            CFArrayRef children = (CFArrayRef)childrenRef;
            CFIndex childCount = CFArrayGetCount(children);
            for (CFIndex idx = 0; idx < childCount; idx++) {
                if (*visitedNodes >= maxNodes || *totalChars >= maxChars) break;
                if (CFAbsoluteTimeGetCurrent() >= deadline) break;
                CFTypeRef childRef = CFArrayGetValueAtIndex(children, idx);
                if (childRef == NULL || CFGetTypeID(childRef) != AXUIElementGetTypeID()) {
                    continue;
                }
                AXUIElementRef child = (AXUIElementRef)childRef;
                walkAXElement(
                    child,
                    chunks,
                    seen,
                    foundUrl,
                    depth + 1,
                    maxDepth,
                    visitedNodes,
                    maxNodes,
                    totalChars,
                    maxChars,
                    deadline
                );
            }
        }
    }

    CFRelease(values);
}

// Forward declaration for helper defined below.
static BOOL hud_ax_bool_attr(AXUIElementRef el, CFStringRef attr, BOOL *out_has_attr);

// Pure decision helper (also exercised directly by Rust unit tests over FFI):
// Returns 1 when a PID's `AXManualAccessibility` probe outcome is final and safe to cache,
// or 0 when a transient error occurred (e.g. Electron app mid-launch timeout) so future calls retry.
int32_t hud_ax_should_cache_manual_ax_result(
    int32_t probe_err,
    int32_t settable,
    int32_t set_err
) {
    if (probe_err == kAXErrorAttributeUnsupported) {
        return 1;
    }
    if (probe_err == kAXErrorSuccess) {
        if (!settable) {
            return 1;
        }
        return (set_err == kAXErrorSuccess) ? 1 : 0;
    }
    return 0;
}

// Pure decision helper (also exercised directly by Rust unit tests over FFI):
// Returns 1 when a Chromium/CEF PID's `AXEnhancedUserInterface` enablement outcome is final and
// safe to cache. Chromium's `BrowserAccessibilityStateImplMac` often returns `kAXErrorCannotComplete`
// (`-25204`) or `kAXErrorNotImplemented` (`-25208`) from `SetAttributeValue` while still flipping
// the attribute to `true` asynchronously, so a verified readback (`verified_enabled == 1`) is
// treated as final; genuine transient failures (`verified_enabled == 0`) return 0 to retry later.
int32_t hud_ax_should_cache_enhanced_ax_result(
    int32_t probe_err,
    int32_t settable,
    int32_t set_err,
    int32_t verified_enabled
) {
    if (verified_enabled) {
        return 1;
    }
    if (probe_err == kAXErrorAttributeUnsupported) {
        return 1;
    }
    if (probe_err == kAXErrorSuccess) {
        if (!settable) {
            return 1;
        }
        return (set_err == kAXErrorSuccess) ? 1 : 0;
    }
    return 0;
}

// Structural detector (also exercised directly by Rust unit tests over FFI):
// Returns 1 when an `.app` bundle embeds a Chromium or CEF framework (`Contents/Frameworks/*.framework`
// containing `chrome_100_percent.pak` or named `Chromium Embedded Framework.framework`), covering
// Chrome, Arc, Brave, Edge, Vivaldi, Opera, ChatGPT/Codex (`Codex Framework.framework`), and any
// other Chromium-derived macOS app without hardcoding bundle IDs or affecting native AppKit apps.
int32_t hud_ax_bundle_has_chromium_framework(const char *bundle_path) {
    if (!bundle_path || bundle_path[0] == '\0') {
        return 0;
    }
    @autoreleasepool {
        NSString *root = [NSString stringWithUTF8String:bundle_path];
        if (!root.length) {
            return 0;
        }
        NSString *fwDir = [root stringByAppendingPathComponent:@"Contents/Frameworks"];
        NSFileManager *fm = [NSFileManager defaultManager];
        NSArray<NSString *> *entries = [fm contentsOfDirectoryAtPath:fwDir error:nil];
        if (!entries.count) {
            return 0;
        }
        for (NSString *entry in entries) {
            if (![entry hasSuffix:@".framework"]) {
                continue;
            }
            if ([entry isEqualToString:@"Chromium Embedded Framework.framework"]) {
                return 1;
            }
            NSString *fwPath = [fwDir stringByAppendingPathComponent:entry];
            NSString *pakVersioned =
                [fwPath stringByAppendingPathComponent:@"Versions/Current/Resources/chrome_100_percent.pak"];
            if ([fm fileExistsAtPath:pakVersioned]) {
                return 1;
            }
            NSString *pakFlat =
                [fwPath stringByAppendingPathComponent:@"Resources/chrome_100_percent.pak"];
            if ([fm fileExistsAtPath:pakFlat]) {
                return 1;
            }
        }
        return 0;
    }
}

// Electron and Chromium/CEF apps keep their renderer DOM accessibility tree disabled until an AX
// client opts in on the application element:
// 1. Electron apps (Antigravity, VS Code, Cursor, Claude Desktop, Slack, Orca, Windsurf, Notion)
//    expose `AXManualAccessibility`, Electron's lightweight opt-in for non-screen-reader utilities.
// 2. Non-Electron Chromium / CEF apps (ChatGPT / `com.openai.codex`, Chrome, Arc, Brave, Edge,
//    Vivaldi, etc.) do NOT implement `AXManualAccessibility` (`kAXErrorAttributeUnsupported`) and
//    require `AXEnhancedUserInterface = true` to materialize `AXWebArea` / `AXTextArea` nodes.
// Native AppKit apps (Finder, Safari, Terminal, Notes, Xcode, etc.) fail both checks and are never
// touched. Cached once per PID once the outcome is final.
static BOOL hud_ax_ensure_manual_accessibility_for_pid(AXUIElementRef app, int32_t pid) {
    if (!app || pid <= 0) {
        return NO;
    }
    static NSMutableSet<NSNumber *> *s_probedPids = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        s_probedPids = [NSMutableSet setWithCapacity:64];
    });
    NSNumber *pidKey = @(pid);
    @synchronized(s_probedPids) {
        if ([s_probedPids containsObject:pidKey]) {
            return NO;
        }
    }

    Boolean settable = false;
    AXError probeErr = AXUIElementIsAttributeSettable(app, CFSTR("AXManualAccessibility"), &settable);
    AXError setErr = kAXErrorFailure;
    BOOL enabledNow = NO;
    BOOL shouldCache = NO;
    useconds_t settleMicros = 25000;

    if (probeErr == kAXErrorSuccess && settable) {
        setErr = AXUIElementSetAttributeValue(
            app,
            CFSTR("AXManualAccessibility"),
            kCFBooleanTrue
        );
        enabledNow = (setErr == kAXErrorSuccess);
        shouldCache = hud_ax_should_cache_manual_ax_result(
            (int32_t)probeErr,
            1,
            (int32_t)setErr
        ) != 0;
    } else if (probeErr == kAXErrorAttributeUnsupported) {
        // Not an Electron app; check structurally whether it embeds a Chromium/CEF framework.
        NSRunningApplication *running =
            [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)pid];
        NSString *bundlePath = running.bundleURL.path;
        BOOL isChromium = bundlePath.length > 0 &&
            hud_ax_bundle_has_chromium_framework([bundlePath UTF8String]) != 0;
        if (!isChromium) {
            shouldCache = YES;
        } else {
            BOOL hasEnhanced = NO;
            BOOL enhancedVal = hud_ax_bool_attr(app, CFSTR("AXEnhancedUserInterface"), &hasEnhanced);
            if (hasEnhanced && enhancedVal) {
                shouldCache = YES;
            } else {
                Boolean enhSettable = false;
                AXError enhProbeErr = AXUIElementIsAttributeSettable(
                    app,
                    CFSTR("AXEnhancedUserInterface"),
                    &enhSettable
                );
                AXError enhSetErr = kAXErrorFailure;
                BOOL verifiedEnabled = NO;
                if (enhProbeErr == kAXErrorSuccess && enhSettable) {
                    enhSetErr = AXUIElementSetAttributeValue(
                        app,
                        CFSTR("AXEnhancedUserInterface"),
                        kCFBooleanTrue
                    );
                    if (enhSetErr == kAXErrorSuccess) {
                        verifiedEnabled = YES;
                    } else {
                        BOOL rbHas = NO;
                        BOOL rbVal = hud_ax_bool_attr(app, CFSTR("AXEnhancedUserInterface"), &rbHas);
                        verifiedEnabled = (rbHas && rbVal);
                    }
                    enabledNow = verifiedEnabled;
                    settleMicros = 35000;
                }
                shouldCache = hud_ax_should_cache_enhanced_ax_result(
                    (int32_t)enhProbeErr,
                    enhSettable ? 1 : 0,
                    (int32_t)enhSetErr,
                    verifiedEnabled ? 1 : 0
                ) != 0;
            }
        }
    } else {
        shouldCache = hud_ax_should_cache_manual_ax_result(
            (int32_t)probeErr,
            settable ? 1 : 0,
            (int32_t)setErr
        ) != 0;
    }

    if (shouldCache) {
        @synchronized(s_probedPids) {
            if (s_probedPids.count >= 256) {
                [s_probedPids removeAllObjects];
            }
            [s_probedPids addObject:pidKey];
        }
    }

    // The very first time we wake a freshly launched Electron/Chromium process's DOM AX tree,
    // give renderer IPC ~25-35ms to materialize the focused node so one-shot callers don't miss.
    // Because `s_probedPids` caches the PID on success, this wait happens at most once per launch.
    if (enabledNow) {
        usleep(settleMicros);
    }
    return enabledNow;
}

// Pure role classifier for container-only `AXWebArea` discovery (unit-tested from Rust via FFI):
//   2  -> target (`AXWebArea`)
//   1  -> primary structural container (walk immediately via BFS)
//   0  -> deferred container (`AXTabGroup`: may hold dozens of tab radio buttons alongside a
//         content view in Safari, so only inspect if primary containers yielded no `AXWebArea`)
//  -1  -> leaf or browser chrome (`AXToolbar`, `AXMenuBar`, buttons, text, etc. — never recurse)
int32_t hud_ax_web_area_search_role_priority(const char *role) {
    if (!role || role[0] == '\0') {
        return 1;
    }
    if (strcmp(role, "AXWebArea") == 0) {
        return 2;
    }
    if (strcmp(role, "AXWindow") == 0 ||
        strcmp(role, "AXGroup") == 0 ||
        strcmp(role, "AXSplitGroup") == 0 ||
        strcmp(role, "AXScrollArea") == 0 ||
        strcmp(role, "AXLayoutArea") == 0 ||
        strcmp(role, "AXSheet") == 0 ||
        strcmp(role, "AXDrawer") == 0 ||
        strcmp(role, "AXApplication") == 0 ||
        strcmp(role, "AXUnknown") == 0) {
        return 1;
    }
    if (strcmp(role, "AXTabGroup") == 0) {
        return 0;
    }
    return -1;
}

typedef AXError (*HudAXUIElementGetWindowFn)(AXUIElementRef element, CGWindowID *idOut);

static bool hud_ax_get_window_id(AXUIElementRef win, uint32_t *out_wid) {
    if (!win || !out_wid) {
        return false;
    }
    static HudAXUIElementGetWindowFn s_getWindowFn = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        s_getWindowFn = (HudAXUIElementGetWindowFn)dlsym(RTLD_DEFAULT, "_AXUIElementGetWindow");
    });
    if (!s_getWindowFn) {
        return false;
    }
    CGWindowID wid = 0;
    if (s_getWindowFn(win, &wid) == kAXErrorSuccess && wid > 0) {
        *out_wid = (uint32_t)wid;
        return true;
    }
    return false;
}

static double hud_ax_element_pixel_area(AXUIElementRef el) {
    if (!el) {
        return 0.0;
    }
    CFTypeRef sizeRef = NULL;
    if (AXUIElementCopyAttributeValue(el, kAXSizeAttribute, &sizeRef) != kAXErrorSuccess || sizeRef == NULL) {
        return 0.0;
    }
    double area = 0.0;
    if (CFGetTypeID(sizeRef) == AXValueGetTypeID()) {
        CGSize sz = CGSizeZero;
        if (AXValueGetValue((AXValueRef)sizeRef, kAXValueTypeCGSize, &sz) && sz.width > 0.0 && sz.height > 0.0) {
            area = (double)sz.width * (double)sz.height;
        }
    }
    CFRelease(sizeRef);
    return area;
}

// Fast two-tier BFS over structural container roles to locate active `AXWebArea` content nodes
// (in Chrome, Arc, Brave, Edge, Safari, and Electron apps) without spending the AX walk budget on
// browser toolbars, bookmarks bars, or dozens of open tab buttons.
// Returns a newly created CFMutableArrayRef of retained AXUIElementRef web areas sorted largest-first
// (caller must CFRelease if non-NULL).
static CFMutableArrayRef hud_ax_collect_web_areas(AXUIElementRef win, CFAbsoluteTime deadline) {
    if (!win) {
        return NULL;
    }
    static CFArrayRef s_probeAttrs = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        CFStringRef attrs[2] = { kAXRoleAttribute, kAXChildrenAttribute };
        s_probeAttrs = CFArrayCreate(kCFAllocatorDefault, (const void **)attrs, 2, &kCFTypeArrayCallBacks);
    });

    CFMutableArrayRef primaryElems = CFArrayCreateMutable(kCFAllocatorDefault, 32, &kCFTypeArrayCallBacks);
    NSMutableArray<NSNumber *> *primaryDepths = [NSMutableArray arrayWithCapacity:32];
    CFMutableArrayRef secondaryElems = CFArrayCreateMutable(kCFAllocatorDefault, 16, &kCFTypeArrayCallBacks);
    NSMutableArray<NSNumber *> *secondaryDepths = [NSMutableArray arrayWithCapacity:16];
    CFMutableArrayRef foundAreas = CFArrayCreateMutable(kCFAllocatorDefault, 4, &kCFTypeArrayCallBacks);

    CFArrayAppendValue(primaryElems, win);
    [primaryDepths addObject:@0];

    const int maxProbeNodes = 120;
    const int maxProbeDepth = 10;
    const CFIndex maxFoundAreas = 4;
    int probed = 0;

    while (probed < maxProbeNodes && CFArrayGetCount(foundAreas) < maxFoundAreas) {
        double remaining = deadline - CFAbsoluteTimeGetCurrent();
        if (remaining <= 0.0) {
            break;
        }
        AXUIElementRef cur = NULL;
        int curDepth = 0;
        if (CFArrayGetCount(primaryElems) > 0) {
            cur = (AXUIElementRef)CFRetain(CFArrayGetValueAtIndex(primaryElems, 0));
            CFArrayRemoveValueAtIndex(primaryElems, 0);
            curDepth = [primaryDepths[0] intValue];
            [primaryDepths removeObjectAtIndex:0];
        } else if (CFArrayGetCount(foundAreas) == 0 && CFArrayGetCount(secondaryElems) > 0) {
            cur = (AXUIElementRef)CFRetain(CFArrayGetValueAtIndex(secondaryElems, 0));
            CFArrayRemoveValueAtIndex(secondaryElems, 0);
            curDepth = [secondaryDepths[0] intValue];
            [secondaryDepths removeObjectAtIndex:0];
        } else {
            break;
        }

        probed++;
        AXUIElementSetMessagingTimeout(cur, (float)fmax(0.03, fmin(0.12, remaining)));
        CFArrayRef values = NULL;
        AXError err = AXUIElementCopyMultipleAttributeValues(cur, s_probeAttrs, 0, &values);
        if (err != kAXErrorSuccess || values == NULL) {
            CFRelease(cur);
            continue;
        }

        CFIndex count = CFArrayGetCount(values);
        NSString *role = count >= 1 ? axValueToNSString(CFArrayGetValueAtIndex(values, 0)) : nil;
        int32_t priority = hud_ax_web_area_search_role_priority(role ? [role UTF8String] : NULL);

        if (priority == 2) {
            CFArrayAppendValue(foundAreas, cur);
        } else if ((priority == 1 || priority == 0) && curDepth < maxProbeDepth && count >= 2) {
            CFTypeRef childrenRef = CFArrayGetValueAtIndex(values, 1);
            if (childrenRef != NULL && CFGetTypeID(childrenRef) == CFArrayGetTypeID()) {
                CFArrayRef children = (CFArrayRef)childrenRef;
                CFIndex childCount = CFArrayGetCount(children);
                if (priority == 0) {
                    // For `AXTabGroup` (e.g. Safari), iterate in reverse and cap fan-out so the
                    // active tab content container (typically last) is visited before dozens of
                    // `AXRadioButton` tab items.
                    CFIndex limit = MIN(childCount, 12);
                    for (CFIndex k = 0; k < limit; k++) {
                        CFIndex idx = childCount - 1 - k;
                        CFTypeRef childRef = CFArrayGetValueAtIndex(children, idx);
                        if (childRef != NULL && CFGetTypeID(childRef) == AXUIElementGetTypeID()) {
                            CFArrayAppendValue(secondaryElems, childRef);
                            [secondaryDepths addObject:@(curDepth + 1)];
                        }
                    }
                } else {
                    CFIndex limit = MIN(childCount, 24);
                    for (CFIndex idx = 0; idx < limit; idx++) {
                        CFTypeRef childRef = CFArrayGetValueAtIndex(children, idx);
                        if (childRef != NULL && CFGetTypeID(childRef) == AXUIElementGetTypeID()) {
                            CFArrayAppendValue(primaryElems, childRef);
                            [primaryDepths addObject:@(curDepth + 1)];
                        }
                    }
                }
            }
        }

        CFRelease(values);
        CFRelease(cur);
    }

    CFRelease(primaryElems);
    CFRelease(secondaryElems);

    CFIndex n = CFArrayGetCount(foundAreas);
    if (n == 0) {
        CFRelease(foundAreas);
        return NULL;
    }

    // Sort multiple web areas largest-first so the primary page content is always walked before
    // any auxiliary sidebar or DevTools pane.
    if (n > 1) {
        double areas[4] = {0};
        for (CFIndex i = 0; i < n && i < 4; i++) {
            areas[i] = hud_ax_element_pixel_area((AXUIElementRef)CFArrayGetValueAtIndex(foundAreas, i));
        }
        for (CFIndex i = 0; i < n; i++) {
            for (CFIndex j = i + 1; j < n; j++) {
                if (areas[j] > areas[i]) {
                    double tmpArea = areas[i];
                    areas[i] = areas[j];
                    areas[j] = tmpArea;
                    CFArrayExchangeValuesAtIndices(foundAreas, i, j);
                }
            }
        }
    }

    return foundAreas;
}

static char *hud_ax_extract_window_element(
    AXUIElementRef app,
    AXUIElementRef win,
    BOOL include_selected_text,
    int max_nodes,
    int max_chars,
    int timeout_ms
) {
    if (!app || !win) {
        return NULL;
    }
    double budgetSecs = timeout_ms > 0
        ? fmax(0.10, fmin(2.0, (double)timeout_ms / 1000.0))
        : 0.25;
    int effectiveMaxNodes = max_nodes > 0 ? max_nodes : 400;
    NSUInteger effectiveMaxChars = max_chars > 0 ? (NSUInteger)max_chars : 6000;

    AXUIElementSetMessagingTimeout(win, (float)fmin(0.25, budgetSecs));
    NSString *title = copyAXStringAttr(win, kAXTitleAttribute) ?: @"";
    NSString *url = nil;
    NSMutableArray<NSString *> *chunks = [NSMutableArray array];
    NSMutableSet<NSString *> *seen = [NSMutableSet set];
    int visited = 0;
    NSUInteger totalChars = 0;
    CFAbsoluteTime start = CFAbsoluteTimeGetCurrent();
    CFAbsoluteTime deadline = start + budgetSecs;

    // Capture any currently highlighted/selected text in the focused UI element first
    // (e.g. highlighted passage in Chrome, Safari, editor, or PDF viewer).
    if (include_selected_text) {
        CFTypeRef focusedElemRef = NULL;
        if (AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute, &focusedElemRef) == kAXErrorSuccess
            && focusedElemRef != NULL) {
            AXUIElementRef focusedElem = (AXUIElementRef)focusedElemRef;
            AXUIElementSetMessagingTimeout(focusedElem, 0.15f);
            NSString *selectedText = hud_ax_is_secure_element(focusedElem)
                ? nil
                : copyAXStringAttr(focusedElem, kAXSelectedTextAttribute);
            if (selectedText != nil) {
                NSString *trimmedSel = [selectedText stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                if (trimmedSel.length > 0) {
                    if (trimmedSel.length > 3000) {
                        trimmedSel = [trimmedSel substringToIndex:3000];
                    }
                    NSString *selBlock = [NSString stringWithFormat:@"[Selected Text]\n%@", trimmedSel];
                    [chunks addObject:selBlock];
                    [seen addObject:trimmedSel];
                    totalChars += selBlock.length;
                }
            }
            CFRelease(focusedElemRef);
        }
    }

    // Prioritize active `AXWebArea` content (browsers & Electron apps) with a deep DOM depth cap
    // so toolbar/bookmarks/tab-strip chrome never starves or pollutes page content.
    CFAbsoluteTime probeDeadline = start + fmin(0.12, budgetSecs * 0.35);
    CFMutableArrayRef webAreas = hud_ax_collect_web_areas(win, probeDeadline);
    NSUInteger chunksBeforeWeb = chunks.count;
    if (webAreas != NULL) {
        CFIndex areaCount = CFArrayGetCount(webAreas);
        for (CFIndex i = 0; i < areaCount; i++) {
            if (visited >= effectiveMaxNodes || totalChars >= effectiveMaxChars) break;
            if (CFAbsoluteTimeGetCurrent() >= deadline) break;
            AXUIElementRef webArea = (AXUIElementRef)CFArrayGetValueAtIndex(webAreas, i);
            walkAXElement(
                webArea,
                chunks,
                seen,
                &url,
                0,
                32,
                &visited,
                effectiveMaxNodes,
                &totalChars,
                effectiveMaxChars,
                deadline
            );
        }
        CFRelease(webAreas);
    }

    // Fallback for native AppKit/SwiftUI windows (Terminal, Notes, Finder, Xcode, etc.) or empty
    // web areas: walk the window directly with a generous depth cap.
    if (chunks.count == chunksBeforeWeb && CFAbsoluteTimeGetCurrent() < deadline) {
        walkAXElement(
            win,
            chunks,
            seen,
            &url,
            0,
            16,
            &visited,
            effectiveMaxNodes,
            &totalChars,
            effectiveMaxChars,
            deadline
        );
    }

    NSMutableDictionary *payload = [NSMutableDictionary dictionary];
    payload[@"title"] = title;
    if (url != nil) {
        payload[@"url"] = url;
    }
    payload[@"text"] = [chunks componentsJoinedByString:@"\n"];

    NSError *jsonError = nil;
    NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&jsonError];
    if (!jsonData || jsonError) {
        return NULL;
    }

    NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
    const char *utf8 = [jsonStr UTF8String];
    return utf8 ? strdup(utf8) : NULL;
}

char *hud_ax_extract_focused_window(int32_t pid, int max_nodes, int max_chars) {
    // Never inspect our own process via AXUIElement on a background thread:
    // macOS dispatches in-process AX queries synchronously into WKWebView, which asserts main-thread-only.
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted() || IsSecureEventInputEnabled()) {
        return NULL;
    }

    @autoreleasepool {
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) {
            return NULL;
        }
        // Bound every Mach AX IPC to 250ms so a hung Electron/IDE app can never stall workers for minutes.
        AXUIElementSetMessagingTimeout(app, 0.25f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);

        CFTypeRef windowRef = NULL;
        AXError err = AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute, &windowRef);
        if (err != kAXErrorSuccess || windowRef == NULL) {
            CFRelease(app);
            return NULL;
        }

        char *result = hud_ax_extract_window_element(
            app,
            (AXUIElementRef)windowRef,
            YES,
            max_nodes,
            max_chars,
            250
        );

        CFRelease(windowRef);
        CFRelease(app);
        return result;
    }
}

char *hud_ax_extract_window_by_id(
    int32_t pid,
    uint32_t window_id,
    const char *title_hint,
    int max_nodes,
    int max_chars,
    int timeout_ms
) {
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted() || IsSecureEventInputEnabled()) {
        return NULL;
    }

    @autoreleasepool {
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) {
            return NULL;
        }
        AXUIElementSetMessagingTimeout(app, 0.25f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);

        NSString *hint = (title_hint && title_hint[0] != '\0')
            ? [[NSString stringWithUTF8String:title_hint]
                stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]]
            : nil;

        AXUIElementRef targetWin = NULL;
        BOOL isFocusedWin = NO;

        // First try matching exact CGWindowID or title hint across all app windows without
        // stealing focus or raising any window.
        if (window_id > 0 || hint.length > 0) {
            CFTypeRef winsRef = NULL;
            if (AXUIElementCopyAttributeValue(app, kAXWindowsAttribute, &winsRef) == kAXErrorSuccess &&
                winsRef != NULL && CFGetTypeID(winsRef) == CFArrayGetTypeID()) {
                CFArrayRef wins = (CFArrayRef)winsRef;
                CFIndex winCount = MIN(CFArrayGetCount(wins), 32);
                AXUIElementRef titleMatch = NULL;
                for (CFIndex i = 0; i < winCount; i++) {
                    CFTypeRef item = CFArrayGetValueAtIndex(wins, i);
                    if (item == NULL || CFGetTypeID(item) != AXUIElementGetTypeID()) {
                        continue;
                    }
                    AXUIElementRef cand = (AXUIElementRef)item;
                    if (window_id > 0) {
                        uint32_t candWid = 0;
                        if (hud_ax_get_window_id(cand, &candWid) && candWid == window_id) {
                            targetWin = (AXUIElementRef)CFRetain(cand);
                            break;
                        }
                    }
                    if (titleMatch == NULL && hint.length > 0) {
                        AXUIElementSetMessagingTimeout(cand, 0.10f);
                        NSString *candTitle = copyAXStringAttr(cand, kAXTitleAttribute) ?: @"";
                        if (candTitle.length > 0 &&
                            ([candTitle isEqualToString:hint] ||
                             [candTitle localizedCaseInsensitiveContainsString:hint] ||
                             [hint localizedCaseInsensitiveContainsString:candTitle])) {
                            titleMatch = (AXUIElementRef)CFRetain(cand);
                        }
                    }
                }
                if (targetWin == NULL && titleMatch != NULL) {
                    targetWin = titleMatch;
                } else if (titleMatch != NULL) {
                    CFRelease(titleMatch);
                }
                CFRelease(winsRef);
            }
        }

        // Fallback to focused window when no specific window_id was requested (or if matching
        // against kAXWindowsAttribute failed).
        if (targetWin == NULL) {
            CFTypeRef focusedWinRef = NULL;
            if (AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute, &focusedWinRef) == kAXErrorSuccess &&
                focusedWinRef != NULL && CFGetTypeID(focusedWinRef) == AXUIElementGetTypeID()) {
                targetWin = (AXUIElementRef)focusedWinRef;
                isFocusedWin = YES;
            }
        }

        char *result = NULL;
        if (targetWin != NULL) {
            result = hud_ax_extract_window_element(
                app,
                targetWin,
                isFocusedWin,
                max_nodes,
                max_chars,
                timeout_ms > 0 ? timeout_ms : 500
            );
            CFRelease(targetWin);
        }

        CFRelease(app);
        return result;
    }
}

char *hud_ax_extract_app_windows(int32_t pid, int max_nodes_per_window, int max_chars_per_window) {
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted()) {
        return NULL;
    }

    @autoreleasepool {
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) {
            return NULL;
        }
        AXUIElementSetMessagingTimeout(app, 0.20f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);

        CFTypeRef winsRef = NULL;
        AXError err = AXUIElementCopyAttributeValue(app, kAXWindowsAttribute, &winsRef);
        if (err != kAXErrorSuccess || winsRef == NULL || CFGetTypeID(winsRef) != CFArrayGetTypeID()) {
            if (winsRef != NULL) CFRelease(winsRef);
            CFRelease(app);
            return NULL;
        }

        CFArrayRef wins = (CFArrayRef)winsRef;
        CFIndex winCount = MIN(CFArrayGetCount(wins), 6);
        int perWinNodes = max_nodes_per_window > 0 ? max_nodes_per_window : 160;
        NSUInteger perWinChars = max_chars_per_window > 0 ? (NSUInteger)max_chars_per_window : 4000;
        CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + 0.18;
        NSMutableArray<NSDictionary *> *outWindows = [NSMutableArray array];

        for (CFIndex i = 0; i < winCount; i++) {
            if (CFAbsoluteTimeGetCurrent() >= deadline) break;
            CFTypeRef item = CFArrayGetValueAtIndex(wins, i);
            if (item == NULL || CFGetTypeID(item) != AXUIElementGetTypeID()) {
                continue;
            }
            AXUIElementRef win = (AXUIElementRef)item;
            AXUIElementSetMessagingTimeout(win, 0.12f);
            NSString *title = copyAXStringAttr(win, kAXTitleAttribute) ?: @"";
            NSString *url = @""; // Non-nil so walkAXElement skips URL attributes for speed.
            NSMutableArray<NSString *> *chunks = [NSMutableArray array];
            NSMutableSet<NSString *> *seen = [NSMutableSet set];
            int visited = 0;
            NSUInteger totalChars = 0;
            walkAXElement(
                win,
                chunks,
                seen,
                &url,
                0,
                10,
                &visited,
                perWinNodes,
                &totalChars,
                perWinChars,
                deadline
            );
            [outWindows addObject:@{
                @"title": title,
                @"texts": chunks
            }];
        }

        CFRelease(winsRef);
        CFRelease(app);

        NSError *jsonError = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:outWindows options:0 error:&jsonError];
        if (!jsonData || jsonError) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

static bool hud_ax_extract_cgpoint(CFTypeRef val, CGPoint *out_pt) {
    if (!val || CFGetTypeID(val) != AXValueGetTypeID()) {
        return false;
    }
    return AXValueGetValue((AXValueRef)val, kAXValueTypeCGPoint, out_pt);
}

static bool hud_ax_extract_cgsize(CFTypeRef val, CGSize *out_sz) {
    if (!val || CFGetTypeID(val) != AXValueGetTypeID()) {
        return false;
    }
    return AXValueGetValue((AXValueRef)val, kAXValueTypeCGSize, out_sz);
}

static NSString *hud_ax_clean_short_str(CFTypeRef val, NSUInteger maxLen) {
    if (!val || CFGetTypeID(val) != CFStringGetTypeID()) {
        return @"";
    }
    NSString *s = [(__bridge NSString *)val stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (s.length == 0) {
        return @"";
    }
    if (s.length > maxLen) {
        s = [s substringToIndex:maxLen];
    }
    return s;
}

static void walkAXInteractiveElements(
    AXUIElementRef element,
    NSMutableArray<NSDictionary *> *outElements,
    int depth,
    int maxDepth,
    int *visited,
    int maxNodes,
    CFAbsoluteTime deadline
) {
    if (!element || CFGetTypeID(element) != AXUIElementGetTypeID() ||
        depth > maxDepth || *visited >= maxNodes ||
        outElements.count >= 240) {
        return;
    }
    double remaining = deadline - CFAbsoluteTimeGetCurrent();
    if (remaining <= 0.0) {
        return;
    }
    AXUIElementSetMessagingTimeout(element, (float)fmax(0.03, fmin(0.15, remaining)));
    (*visited)++;

    static CFArrayRef queryAttrs = NULL;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        const void *keys[] = {
            kAXRoleAttribute,
            kAXSubroleAttribute,
            kAXTitleAttribute,
            kAXDescriptionAttribute,
            kAXHelpAttribute,
            kAXValueAttribute,
            kAXPositionAttribute,
            kAXSizeAttribute,
            kAXEnabledAttribute,
            kAXChildrenAttribute,
        };
        queryAttrs = CFArrayCreate(kCFAllocatorDefault, keys, 10, &kCFTypeArrayCallBacks);
    });

    CFArrayRef values = NULL;
    AXError err = AXUIElementCopyMultipleAttributeValues(element, queryAttrs, 0, &values);
    if (err != kAXErrorSuccess || values == NULL) {
        return;
    }
    CFIndex count = CFArrayGetCount(values);
    if (count < 10) {
        CFRelease(values);
        return;
    }

    NSString *role = hud_ax_clean_short_str(CFArrayGetValueAtIndex(values, 0), 64);
    NSString *subrole = hud_ax_clean_short_str(CFArrayGetValueAtIndex(values, 1), 64);
    if (hud_ax_is_secure_role_subrole(role, subrole)) {
        CFRelease(values);
        return;
    }
    NSString *title = hud_ax_clean_short_str(CFArrayGetValueAtIndex(values, 2), 160);
    NSString *desc = hud_ax_clean_short_str(CFArrayGetValueAtIndex(values, 3), 160);
    NSString *help = hud_ax_clean_short_str(CFArrayGetValueAtIndex(values, 4), 160);
    NSString *valStr = hud_ax_clean_short_str(CFArrayGetValueAtIndex(values, 5), 120);

    CGPoint pt = CGPointZero;
    CGSize sz = CGSizeZero;
    bool hasBounds = hud_ax_extract_cgpoint(CFArrayGetValueAtIndex(values, 6), &pt)
        && hud_ax_extract_cgsize(CFArrayGetValueAtIndex(values, 7), &sz);

    BOOL enabled = YES;
    CFTypeRef enabledVal = CFArrayGetValueAtIndex(values, 8);
    if (enabledVal && CFGetTypeID(enabledVal) == CFBooleanGetTypeID()) {
        enabled = CFBooleanGetValue((CFBooleanRef)enabledVal) ? YES : NO;
    }

    bool hasText = (title.length > 0 || desc.length > 0 || help.length > 0 || valStr.length > 0);
    bool isUsefulRole =
        [role isEqualToString:@"AXButton"] ||
        [role isEqualToString:@"AXLink"] ||
        [role isEqualToString:@"AXMenuItem"] ||
        [role isEqualToString:@"AXMenuButton"] ||
        [role isEqualToString:@"AXMenuBarItem"] ||
        [role isEqualToString:@"AXTab"] ||
        [role isEqualToString:@"AXRadioButton"] ||
        [role isEqualToString:@"AXCheckBox"] ||
        [role isEqualToString:@"AXPopUpButton"] ||
        [role isEqualToString:@"AXComboBox"] ||
        [role isEqualToString:@"AXTextField"] ||
        [role isEqualToString:@"AXTextArea"] ||
        [role isEqualToString:@"AXSearchField"] ||
        [role isEqualToString:@"AXToolbarButton"] ||
        [role isEqualToString:@"AXDisclosureTriangle"] ||
        [role isEqualToString:@"AXRow"] ||
        [role isEqualToString:@"AXCell"] ||
        [role isEqualToString:@"AXStaticText"] ||
        ([role isEqualToString:@"AXGroup"] && (title.length > 0 || desc.length > 0));

    if (hasBounds && hasText && isUsefulRole &&
        sz.width >= 6.0 && sz.height >= 6.0 &&
        sz.width <= 3200.0 && sz.height <= 1800.0) {
        [outElements addObject:@{
            @"role": role,
            @"title": title,
            @"description": desc,
            @"help": help,
            @"value": valStr,
            @"x": @(pt.x),
            @"y": @(pt.y),
            @"w": @(sz.width),
            @"h": @(sz.height),
            @"enabled": @(enabled)
        }];
    }

    CFTypeRef childrenVal = CFArrayGetValueAtIndex(values, 9);
    if (childrenVal && CFGetTypeID(childrenVal) == CFArrayGetTypeID()) {
        CFArrayRef children = (CFArrayRef)childrenVal;
        CFIndex childCount = CFArrayGetCount(children);
        CFIndex limit = childCount > 64 ? 64 : childCount;
        for (CFIndex i = 0; i < limit; i++) {
            if (*visited >= maxNodes || outElements.count >= 240 ||
                CFAbsoluteTimeGetCurrent() >= deadline) {
                break;
            }
            const void *childRef = CFArrayGetValueAtIndex(children, i);
            if (!childRef || CFGetTypeID(childRef) != AXUIElementGetTypeID()) {
                continue;
            }
            walkAXInteractiveElements(
                (AXUIElementRef)childRef,
                outElements,
                depth + 1,
                maxDepth,
                visited,
                maxNodes,
                deadline
            );
        }
    }

    CFRelease(values);
}

// Lists interactive/labeled AX UI elements with exact screen-point bounds in the focused window
// of `pid` (never queries self pid). Bounded by a 260ms wall-clock budget.
char *hud_ax_list_interactive_elements(int32_t pid, int max_nodes) {
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted()) {
        return NULL;
    }

    @autoreleasepool {
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) {
            return NULL;
        }
        AXUIElementSetMessagingTimeout(app, 0.20f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);

        CFTypeRef windowRef = NULL;
        AXError err = AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute, &windowRef);
        if (err != kAXErrorSuccess || windowRef == NULL) {
            CFRelease(app);
            return NULL;
        }

        AXUIElementRef win = (AXUIElementRef)windowRef;
        AXUIElementSetMessagingTimeout(win, 0.20f);

        NSMutableArray<NSDictionary *> *elements = [NSMutableArray array];
        int visited = 0;
        CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + 0.26;
        walkAXInteractiveElements(
            win,
            elements,
            0,
            12,
            &visited,
            max_nodes > 0 ? max_nodes : 450,
            deadline
        );

        CFRelease(windowRef);
        CFRelease(app);

        NSError *jsonError = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:elements options:0 error:&jsonError];
        if (!jsonData || jsonError) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

static NSString *trimConciseAX(NSString *raw) {
    if (raw == nil) return nil;
    NSString *trimmed = [raw stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (trimmed.length < 2 || trimmed.length > 160) return nil;
    // Collapse internal newlines so single-line badges stay tidy.
    NSRange nl = [trimmed rangeOfCharacterFromSet:[NSCharacterSet newlineCharacterSet]];
    if (nl.location != NSNotFound) {
        trimmed = [[trimmed substringToIndex:nl.location]
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    }
    return trimmed.length >= 2 ? trimmed : nil;
}

static NSString *findSelectedTabTitle(AXUIElementRef tabGroup) {
    CFTypeRef tabsRef = NULL;
    if (AXUIElementCopyAttributeValue(tabGroup, kAXTabsAttribute, &tabsRef) != kAXErrorSuccess || tabsRef == NULL) {
        if (AXUIElementCopyAttributeValue(tabGroup, kAXChildrenAttribute, &tabsRef) != kAXErrorSuccess || tabsRef == NULL) {
            return nil;
        }
    }
    NSString *result = nil;
    if (CFGetTypeID(tabsRef) == CFArrayGetTypeID()) {
        CFArrayRef arr = (CFArrayRef)tabsRef;
        CFIndex count = MIN(CFArrayGetCount(arr), 24);
        for (CFIndex i = 0; i < count; i++) {
            CFTypeRef item = CFArrayGetValueAtIndex(arr, i);
            if (!item || CFGetTypeID(item) != AXUIElementGetTypeID()) continue;
            AXUIElementRef tab = (AXUIElementRef)item;
            AXUIElementSetMessagingTimeout(tab, 0.04f);
            CFTypeRef valRef = NULL;
            BOOL selected = NO;
            if (AXUIElementCopyAttributeValue(tab, kAXValueAttribute, &valRef) == kAXErrorSuccess && valRef != NULL) {
                if (CFGetTypeID(valRef) == CFNumberGetTypeID()) {
                    int n = 0;
                    if (CFNumberGetValue((CFNumberRef)valRef, kCFNumberIntType, &n) && n == 1) {
                        selected = YES;
                    }
                } else if (CFGetTypeID(valRef) == CFBooleanGetTypeID() && valRef == kCFBooleanTrue) {
                    selected = YES;
                }
                CFRelease(valRef);
            }
            if (!selected) {
                CFTypeRef selRef = NULL;
                if (AXUIElementCopyAttributeValue(tab, kAXSelectedAttribute, &selRef) == kAXErrorSuccess && selRef != NULL) {
                    if (CFGetTypeID(selRef) == CFBooleanGetTypeID() && selRef == kCFBooleanTrue) {
                        selected = YES;
                    }
                    CFRelease(selRef);
                }
            }
            if (selected) {
                NSString *t = trimConciseAX(copyAXStringAttr(tab, kAXTitleAttribute));
                if (!t) t = trimConciseAX(copyAXStringAttr(tab, kAXDescriptionAttribute));
                if (t) {
                    result = t;
                    break;
                }
            }
        }
    }
    CFRelease(tabsRef);
    return result;
}

// Fast (<2ms) focused-element + ancestor landmark/tab/document inspection for granular
static BOOL hud_ax_bool_attr(AXUIElementRef el, CFStringRef attr, BOOL *out_has_attr) {
    if (out_has_attr) *out_has_attr = NO;
    if (!el) return NO;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(el, attr, &val) != kAXErrorSuccess || val == NULL) {
        return NO;
    }
    BOOL result = NO;
    if (CFGetTypeID(val) == CFBooleanGetTypeID()) {
        if (out_has_attr) *out_has_attr = YES;
        result = CFBooleanGetValue((CFBooleanRef)val) ? YES : NO;
    } else if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        int num = 0;
        if (CFNumberGetValue((CFNumberRef)val, kCFNumberIntType, &num)) {
            if (out_has_attr) *out_has_attr = YES;
            result = (num != 0);
        }
    }
    CFRelease(val);
    return result;
}

static BOOL hud_cstr_eq(const char *a, const char *b) {
    return a != NULL && b != NULL && strcmp(a, b) == 0;
}

static BOOL hud_ax_role_is_secure(const char *role, const char *subrole) {
    return hud_cstr_eq(role, "AXSecureTextField") ||
           hud_cstr_eq(role, "AXPasswordField") ||
           hud_cstr_eq(subrole, "AXSecureTextField");
}

static BOOL hud_ax_role_is_text_entry(const char *role) {
    return hud_cstr_eq(role, "AXTextField") ||
           hud_cstr_eq(role, "AXTextArea") ||
           hud_cstr_eq(role, "AXSearchField") ||
           hud_cstr_eq(role, "AXComboBox");
}

static BOOL hud_ax_role_is_non_text_control(const char *role) {
    return hud_cstr_eq(role, "AXButton") ||
           hud_cstr_eq(role, "AXMenuItem") ||
           hud_cstr_eq(role, "AXPopUpButton") ||
           hud_cstr_eq(role, "AXSheet") ||
           hud_cstr_eq(role, "AXWindow") ||
           hud_cstr_eq(role, "AXApplication");
}

// Pure editability classifier shared by `hud_ax_element_editable_state` and Rust FFI unit tests.
// Inputs:
// - `ax_editable_attr`: -1 = absent, 0 = false, 1 = true
// - `ax_value_settable`: -1 = unknown/error, 0 = false, 1 = true
// - `has_editable_ancestor`: 0 = absent, 1 = present
// Returns:
// -  1 = editable
// -  0 = non-editable (including password/secure fields and non-text controls)
// - -1 = inconclusive (caller should fall back to 3-hop parent walk for AXStaticText/AXGroup/AXGenericElement)
int32_t hud_ax_classify_editable_snapshot(
    const char *role,
    const char *subrole,
    int32_t ax_editable_attr,
    int32_t ax_value_settable,
    int32_t has_editable_ancestor,
    const char *editable_ancestor_role,
    const char *editable_ancestor_subrole
) {
    if (hud_ax_role_is_secure(role, subrole)) {
        return 0;
    }
    if (hud_ax_role_is_non_text_control(role)) {
        return 0;
    }
    if (ax_editable_attr >= 0) {
        return ax_editable_attr ? 1 : 0;
    }
    if (hud_ax_role_is_text_entry(role)) {
        return (ax_value_settable == 0) ? 0 : 1;
    }
    if (has_editable_ancestor) {
        return hud_ax_role_is_secure(editable_ancestor_role, editable_ancestor_subrole) ? 0 : 1;
    }
    return -1;
}

// Determines whether an AXUIElement is an editable text input (returns 1 = editable, 0 = non-editable).
// Password / secure fields intentionally return 0 so voice typing never injects into credentials.
static int32_t hud_ax_element_editable_state(AXUIElementRef el, NSString *roleOpt) {
    if (!el) return -1;
    NSString *role = roleOpt ?: copyAXStringAttr(el, kAXRoleAttribute);
    const char *roleUtf8 = role ? [role UTF8String] : NULL;
    NSString *subrole = copyAXStringAttr(el, kAXSubroleAttribute);
    const char *subroleUtf8 = subrole ? [subrole UTF8String] : NULL;

    // Fast reject secure fields and non-text controls before issuing additional Mach AX queries.
    if (hud_ax_role_is_secure(roleUtf8, subroleUtf8) || hud_ax_role_is_non_text_control(roleUtf8)) {
        return hud_ax_classify_editable_snapshot(roleUtf8, subroleUtf8, -1, -1, 0, NULL, NULL);
    }

    // Explicit AXEditable attribute (exposed by Chromium/WebKit contenteditable elements and native inputs).
    BOOL hasEditable = NO;
    BOOL editableVal = hud_ax_bool_attr(el, CFSTR("AXEditable"), &hasEditable);
    if (hasEditable) {
        return hud_ax_classify_editable_snapshot(roleUtf8, subroleUtf8, editableVal ? 1 : 0, -1, 0, NULL, NULL);
    }

    // Standard text-entry roles: confirm AXValue is actually settable (read-only text fields return false).
    if (hud_ax_role_is_text_entry(roleUtf8)) {
        Boolean settable = false;
        int32_t settableState = -1;
        if (AXUIElementIsAttributeSettable(el, kAXValueAttribute, &settable) == kAXErrorSuccess) {
            settableState = settable ? 1 : 0;
        }
        return hud_ax_classify_editable_snapshot(roleUtf8, subroleUtf8, -1, settableState, 0, NULL, NULL);
    }

    // Chromium / Electron / WebKit expose `AXEditableAncestor` on every element inside a
    // `contenteditable` editor or rich text box regardless of DOM nesting depth (e.g.
    // Antigravity, ProseMirror, Lexical, TipTap, CodeMirror, Notion, Slack, Claude).
    CFTypeRef editableAncestorRef = NULL;
    if (AXUIElementCopyAttributeValue(el, CFSTR("AXEditableAncestor"), &editableAncestorRef) == kAXErrorSuccess &&
        editableAncestorRef != NULL) {
        int32_t ancState = -1;
        if (CFGetTypeID(editableAncestorRef) == AXUIElementGetTypeID()) {
            AXUIElementRef anc = (AXUIElementRef)editableAncestorRef;
            AXUIElementSetMessagingTimeout(anc, 0.025f);
            NSString *ancRole = copyAXStringAttr(anc, kAXRoleAttribute);
            NSString *ancSubrole = copyAXStringAttr(anc, kAXSubroleAttribute);
            ancState = hud_ax_classify_editable_snapshot(
                roleUtf8,
                subroleUtf8,
                -1,
                -1,
                1,
                ancRole ? [ancRole UTF8String] : NULL,
                ancSubrole ? [ancSubrole UTF8String] : NULL
            );
        }
        CFRelease(editableAncestorRef);
        if (ancState >= 0) {
            return ancState;
        }
    }

    // Rich web & Electron editors (Orca, Claude, ChatGPT, Notion, Slack, Gmail, CodeMirror,
    // ProseMirror, xterm.js) often focus an AXStaticText/AXGroup/AXGenericElement nested 1-3 hops
    // inside an editable AXTextArea / contenteditable container. Walk up to 3 ancestors safely.
    if (role && ([role isEqualToString:@"AXStaticText"] ||
                 [role isEqualToString:@"AXGroup"] ||
                 [role isEqualToString:@"AXGenericElement"])) {
        AXUIElementRef cur = el;
        CFRetain(cur);
        for (int hop = 0; hop < 3; hop++) {
            CFTypeRef parentRef = NULL;
            if (AXUIElementCopyAttributeValue(cur, kAXParentAttribute, &parentRef) != kAXErrorSuccess || parentRef == NULL) {
                break;
            }
            if (CFGetTypeID(parentRef) != AXUIElementGetTypeID()) {
                CFRelease(parentRef);
                break;
            }
            AXUIElementRef parent = (AXUIElementRef)parentRef;
            AXUIElementSetMessagingTimeout(parent, 0.025f);
            NSString *pRole = copyAXStringAttr(parent, kAXRoleAttribute);
            if (pRole && ([pRole isEqualToString:@"AXSecureTextField"] ||
                          [pRole isEqualToString:@"AXPasswordField"])) {
                CFRelease(parentRef);
                CFRelease(cur);
                return 0;
            }
            if (pRole && ([pRole isEqualToString:@"AXWebArea"] ||
                          [pRole isEqualToString:@"AXWindow"] ||
                          [pRole isEqualToString:@"AXApplication"])) {
                CFRelease(parentRef);
                break;
            }
            BOOL pHasEditable = NO;
            BOOL pEditable = hud_ax_bool_attr(parent, CFSTR("AXEditable"), &pHasEditable);
            if (pHasEditable) {
                CFRelease(parentRef);
                CFRelease(cur);
                return pEditable ? 1 : 0;
            }
            if (pRole && ([pRole isEqualToString:@"AXTextArea"] || [pRole isEqualToString:@"AXTextField"])) {
                Boolean pSettable = false;
                BOOL ok = (AXUIElementIsAttributeSettable(parent, kAXValueAttribute, &pSettable) != kAXErrorSuccess) || pSettable;
                CFRelease(parentRef);
                CFRelease(cur);
                return ok ? 1 : 0;
            }
            CFRelease(cur);
            cur = parent; // transfers ownership of parentRef
        }
        CFRelease(cur);
    }

    return 0;
}

static BOOL hud_pid_is_terminal_app(int32_t pid) {
    NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)pid];
    NSString *bid = app.bundleIdentifier;
    if (!bid) return NO;
    return [bid isEqualToString:@"com.apple.Terminal"] ||
           [bid isEqualToString:@"com.googlecode.iterm2"] ||
           [bid isEqualToString:@"com.mitchellh.ghostty"] ||
           [bid isEqualToString:@"org.alacritty"] ||
           [bid isEqualToString:@"net.kovidgoyal.kitty"] ||
           [bid isEqualToString:@"com.github.wez.wezterm"] ||
           [bid hasPrefix:@"dev.warp.Warp"] ||
           [bid isEqualToString:@"co.zeit.hyper"];
}

// Fast (<2ms) check whether the currently focused element in `pid` accepts editable text input.
// Returns: 1 = editable text field/caret, 0 = non-editable (reading webpage/doc/password), -1 = unknown.
int32_t hud_ax_is_focused_element_editable(int32_t pid) {
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted()) {
        return -1;
    }
    // Never treat macOS Secure Event Input (password fields, sudo prompts, SecurityAgent) as editable.
    if (IsSecureEventInputEnabled()) {
        return 0;
    }
    @autoreleasepool {
        BOOL isTerminal = hud_pid_is_terminal_app(pid);
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) {
            return -1;
        }
        AXUIElementSetMessagingTimeout(app, 0.05f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);
        CFTypeRef focusedRef = NULL;
        if (AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute, &focusedRef) != kAXErrorSuccess || focusedRef == NULL) {
            CFRelease(app);
            // GPU-rendered terminal emulators (Ghostty/Alacritty/Kitty) often expose no AX focus element.
            return isTerminal ? 1 : -1;
        }
        AXUIElementRef focused = (AXUIElementRef)focusedRef;
        AXUIElementSetMessagingTimeout(focused, 0.04f);
        NSString *role = copyAXStringAttr(focused, kAXRoleAttribute);
        int32_t res = hud_ax_element_editable_state(focused, role);
        // Native macOS terminals (Terminal.app, iTerm2, Warp) mark their terminal AXTextArea as
        // read-only (AXValue not settable) even though the terminal accepts keyboard typing.
        if (res == 0 && isTerminal && role &&
            !([role isEqualToString:@"AXSecureTextField"] ||
              [role isEqualToString:@"AXPasswordField"] ||
              [role isEqualToString:@"AXButton"] ||
              [role isEqualToString:@"AXMenuItem"] ||
              [role isEqualToString:@"AXPopUpButton"] ||
              [role isEqualToString:@"AXSheet"])) {
            NSString *subrole = copyAXStringAttr(focused, kAXSubroleAttribute);
            if (!(subrole && [subrole isEqualToString:@"AXSecureTextField"])) {
                res = 1;
            }
        }
        CFRelease(focused);
        CFRelease(app);
        return res;
    }
}

// conversation/context detection across ANY macOS app (Slack, Chrome, VS Code, Orca, Terminal, etc.).
char *hud_ax_focused_context(int32_t pid) {
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted()) {
        return NULL;
    }

    @autoreleasepool {
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) {
            return NULL;
        }
        AXUIElementSetMessagingTimeout(app, 0.08f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);

        NSMutableDictionary *payload = [NSMutableDictionary dictionary];

        // 1. Focused window title + document path/URL (fast native context for IDEs, Terminal, Finder, etc.)
        CFTypeRef winRef = NULL;
        if (AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute, &winRef) == kAXErrorSuccess && winRef != NULL) {
            AXUIElementRef win = (AXUIElementRef)winRef;
            AXUIElementSetMessagingTimeout(win, 0.06f);
            NSString *wTitle = trimConciseAX(copyAXStringAttr(win, kAXTitleAttribute));
            if (wTitle) payload[@"windowTitle"] = wTitle;
            NSString *wDoc = trimConciseAX(copyAXStringAttr(win, kAXDocumentAttribute));
            if (wDoc) payload[@"windowDocument"] = wDoc;
            CFRelease(winRef);
        }

        // 2. Focused UI element + up to 12 ancestor hops for tab/landmark/web-area context.
        static CFArrayRef s_ctxAttrs = NULL;
        static dispatch_once_t ctxOnce;
        dispatch_once(&ctxOnce, ^{
            CFStringRef attrs[9] = {
                kAXRoleAttribute,
                kAXTitleAttribute,
                kAXDescriptionAttribute,
                kAXPlaceholderValueAttribute,
                kAXIdentifierAttribute,
                CFSTR("AXDOMIdentifier"),
                CFSTR("AXURL"),
                kAXDocumentAttribute,
                kAXParentAttribute
            };
            s_ctxAttrs = CFArrayCreate(kCFAllocatorDefault, (const void **)attrs, 9, &kCFTypeArrayCallBacks);
        });

        CFTypeRef focusedRef = NULL;
        if (AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute, &focusedRef) == kAXErrorSuccess && focusedRef != NULL) {
            AXUIElementRef cur = (AXUIElementRef)CFRetain(focusedRef);
            CFRelease(focusedRef);

            NSString *tabTitle = nil;
            NSString *landmark = nil;
            NSString *webTitle = nil;
            NSString *webUrl = nil;
            CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + 0.06;

            for (int depth = 0; depth < 12 && cur != NULL; depth++) {
                if (CFAbsoluteTimeGetCurrent() >= deadline) break;
                AXUIElementSetMessagingTimeout(cur, 0.04f);
                CFArrayRef values = NULL;
                AXError err = AXUIElementCopyMultipleAttributeValues(cur, s_ctxAttrs, 0, &values);
                if (err != kAXErrorSuccess || values == NULL) {
                    break;
                }
                CFIndex count = CFArrayGetCount(values);
                NSString *role = count > 0 ? axValueToNSString(CFArrayGetValueAtIndex(values, 0)) : nil;
                NSString *title = count > 1 ? trimConciseAX(axValueToNSString(CFArrayGetValueAtIndex(values, 1))) : nil;
                NSString *desc = count > 2 ? trimConciseAX(axValueToNSString(CFArrayGetValueAtIndex(values, 2))) : nil;
                NSString *placeholder = count > 3 ? trimConciseAX(axValueToNSString(CFArrayGetValueAtIndex(values, 3))) : nil;
                NSString *ident = count > 4 ? trimConciseAX(axValueToNSString(CFArrayGetValueAtIndex(values, 4))) : nil;
                NSString *domId = count > 5 ? trimConciseAX(axValueToNSString(CFArrayGetValueAtIndex(values, 5))) : nil;
                NSString *axUrl = count > 6 ? trimConciseAX(axValueToNSString(CFArrayGetValueAtIndex(values, 6))) : nil;
                NSString *doc = count > 7 ? trimConciseAX(axValueToNSString(CFArrayGetValueAtIndex(values, 7))) : nil;

                if (depth == 0) {
                    if (role.length > 0) payload[@"focusedRole"] = role;
                    NSString *fLabel = placeholder ?: (desc ?: title);
                    if (fLabel) payload[@"focusedLabel"] = fLabel;
                    NSString *fId = domId ?: ident;
                    if (fId) payload[@"focusedId"] = fId;
                    int32_t editableState = hud_ax_element_editable_state(cur, role);
                    if (editableState == 0 && hud_pid_is_terminal_app(pid) && role &&
                        !([role isEqualToString:@"AXSecureTextField"] ||
                          [role isEqualToString:@"AXPasswordField"] ||
                          [role isEqualToString:@"AXButton"] ||
                          [role isEqualToString:@"AXMenuItem"] ||
                          [role isEqualToString:@"AXPopUpButton"] ||
                          [role isEqualToString:@"AXSheet"])) {
                        NSString *subrole = copyAXStringAttr(cur, kAXSubroleAttribute);
                        if (!(subrole && [subrole isEqualToString:@"AXSecureTextField"])) {
                            editableState = 1;
                        }
                    }
                    if (editableState >= 0) {
                        payload[@"focusedEditable"] = @(editableState == 1);
                    }
                } else {
                    if (tabTitle == nil && [role isEqualToString:@"AXTabGroup"]) {
                        tabTitle = findSelectedTabTitle(cur);
                    }
                    if ([role isEqualToString:@"AXWebArea"]) {
                        if (webTitle == nil && (title || desc)) {
                            webTitle = title ?: desc;
                        }
                        if (webUrl == nil && axUrl && ([axUrl hasPrefix:@"http://"] || [axUrl hasPrefix:@"https://"])) {
                            webUrl = axUrl;
                        }
                    }
                    if (payload[@"windowDocument"] == nil && doc) {
                        payload[@"windowDocument"] = doc;
                    }
                    if (landmark == nil &&
                        ([role isEqualToString:@"AXGroup"] ||
                         [role isEqualToString:@"AXScrollArea"] ||
                         [role isEqualToString:@"AXSplitGroup"] ||
                         [role isEqualToString:@"AXSheet"] ||
                         [role isEqualToString:@"AXTabGroup"])) {
                        NSString *cand = desc ?: title;
                        if (cand) {
                            NSString *low = [cand lowercaseString];
                            if (![low isEqualToString:@"main"] &&
                                ![low isEqualToString:@"content"] &&
                                ![low isEqualToString:@"application"] &&
                                ![low isEqualToString:@"window"] &&
                                ![low isEqualToString:@"document"]) {
                                landmark = cand;
                            }
                        }
                    }
                }

                AXUIElementRef nextParent = NULL;
                if (count > 8) {
                    CFTypeRef pRef = CFArrayGetValueAtIndex(values, 8);
                    if (pRef != NULL && CFGetTypeID(pRef) == AXUIElementGetTypeID()) {
                        nextParent = (AXUIElementRef)CFRetain(pRef);
                    }
                }
                CFRelease(values);
                CFRelease(cur);
                cur = nextParent;
            }
            if (cur != NULL) {
                CFRelease(cur);
            }

            if (tabTitle) payload[@"tabTitle"] = tabTitle;
            if (landmark) payload[@"landmark"] = landmark;
            if (webTitle) payload[@"webTitle"] = webTitle;
            if (webUrl) payload[@"webUrl"] = webUrl;
        }

        CFRelease(app);

        if (payload.count == 0) {
            return NULL;
        }
        NSError *jsonError = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&jsonError];
        if (!jsonData || jsonError) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

// Fast (<3ms) selected-text + screen bounding rect inspection for Highlight-to-Ask across any app.
// Never inspects secure password fields or Computer HUD's own windows.
char *hud_ax_selected_text(int32_t pid) {
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted() || IsSecureEventInputEnabled()) {
        return NULL;
    }

    @autoreleasepool {
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) {
            return NULL;
        }
        AXUIElementSetMessagingTimeout(app, 0.06f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);

        CFTypeRef focusedRef = NULL;
        if (AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute, &focusedRef) != kAXErrorSuccess || focusedRef == NULL) {
            CFRelease(app);
            return NULL;
        }
        AXUIElementRef focused = (AXUIElementRef)focusedRef;
        AXUIElementSetMessagingTimeout(focused, 0.05f);

        if (hud_ax_is_secure_element(focused)) {
            CFRelease(focused);
            CFRelease(app);
            return NULL;
        }

        NSString *selected = copyAXStringAttr(focused, kAXSelectedTextAttribute);
        if (selected == nil) {
            CFRelease(focused);
            CFRelease(app);
            return NULL;
        }
        NSString *trimmed = [selected stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (trimmed.length < 2 || trimmed.length > 420) {
            CFRelease(focused);
            CFRelease(app);
            return NULL;
        }

        bool hasBounds = false;
        CGRect selBounds = CGRectZero;
        CFTypeRef rangeRef = NULL;
        if (AXUIElementCopyAttributeValue(focused, kAXSelectedTextRangeAttribute, &rangeRef) == kAXErrorSuccess && rangeRef != NULL) {
            CFTypeRef boundsRef = NULL;
            if (AXUIElementCopyParameterizedAttributeValue(
                    focused,
                    kAXBoundsForRangeParameterizedAttribute,
                    rangeRef,
                    &boundsRef) == kAXErrorSuccess && boundsRef != NULL) {
                if (CFGetTypeID(boundsRef) == AXValueGetTypeID()) {
                    CGRect rect = CGRectZero;
                    if (AXValueGetValue((AXValueRef)boundsRef, kAXValueCGRectType, &rect)) {
                        if (isfinite(rect.origin.x) && isfinite(rect.origin.y) &&
                            rect.size.width > 1.0 && rect.size.height > 1.0) {
                            selBounds = rect;
                            hasBounds = true;
                        }
                    }
                }
                CFRelease(boundsRef);
            }
            CFRelease(rangeRef);
        }

        NSString *role = copyAXStringAttr(focused, kAXRoleAttribute);
        int32_t editableState = hud_ax_element_editable_state(focused, role);
        // Note: unlike `hud_ax_is_focused_element_editable` (which marks terminals typable for
        // Voice Typing), terminal scrollback in native terminals (Terminal.app, iTerm2, Warp) is
        // read-only (`AXValue` not settable), so we intentionally leave `editableState == 0` here
        // to allow Smart Reading Mode Highlight-to-Explain on selected terminal output.
        bool isEditable = (editableState == 1);

        CFRelease(focused);
        CFRelease(app);

        NSPoint mouseLoc = [NSEvent mouseLocation];
        double primaryH = CGDisplayBounds(CGMainDisplayID()).size.height;
        double mouseAxX = (double)mouseLoc.x;
        double mouseAxY = primaryH - (double)mouseLoc.y;

        NSDictionary *payload = @{
            @"text": trimmed,
            @"hasBounds": @(hasBounds),
            @"x": @(hasBounds ? selBounds.origin.x : mouseAxX),
            @"y": @(hasBounds ? selBounds.origin.y : mouseAxY),
            @"width": @(hasBounds ? selBounds.size.width : 0.0),
            @"height": @(hasBounds ? selBounds.size.height : 0.0),
            @"mouseX": @(mouseAxX),
            @"mouseY": @(mouseAxY),
            @"isEditable": @(isEditable)
        };
        NSError *jsonError = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&jsonError];
        if (!jsonData || jsonError) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

// On-device macOS Speech Recognition (Speech.framework) over a recorded WAV file.
// Returns JSON: {"ok": true, "text": "..."} or {"ok": false, "error": "..."}.
char *hud_macos_speech_transcribe_wav(const char *wav_path, const char *locale_id) {
    if (wav_path == NULL) {
        return strdup("{\"ok\":false,\"error\":\"missing audio file path\"}");
    }

    if (@available(macOS 10.15, *)) {
        @autoreleasepool {
            __block SFSpeechRecognizerAuthorizationStatus authStatus = [SFSpeechRecognizer authorizationStatus];
            if (authStatus == SFSpeechRecognizerAuthorizationStatusNotDetermined) {
                dispatch_semaphore_t authSem = dispatch_semaphore_create(0);
                [SFSpeechRecognizer requestAuthorization:^(SFSpeechRecognizerAuthorizationStatus status) {
                    authStatus = status;
                    dispatch_semaphore_signal(authSem);
                }];
                if (dispatch_semaphore_wait(authSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(15 * NSEC_PER_SEC))) != 0) {
                    return strdup("{\"ok\":false,\"error\":\"Speech Recognition permission prompt timed out\"}");
                }
            }

            if (authStatus != SFSpeechRecognizerAuthorizationStatusAuthorized) {
                return strdup("{\"ok\":false,\"error\":\"Speech Recognition permission denied. Allow Computer HUD in System Settings -> Privacy & Security -> Speech Recognition.\"}");
            }

            NSString *locStr = (locale_id != NULL && strlen(locale_id) > 0)
                ? [NSString stringWithUTF8String:locale_id]
                : @"en-US";
            NSLocale *locale = [NSLocale localeWithLocaleIdentifier:locStr];
            SFSpeechRecognizer *recognizer = [[SFSpeechRecognizer alloc] initWithLocale:locale];
            if (!recognizer || !recognizer.isAvailable) {
                recognizer = [[SFSpeechRecognizer alloc] init];
            }
            if (!recognizer || !recognizer.isAvailable) {
                return strdup("{\"ok\":false,\"error\":\"macOS Speech Recognizer is currently unavailable\"}");
            }

            NSString *pathStr = [NSString stringWithUTF8String:wav_path];
            NSURL *fileUrl = [NSURL fileURLWithPath:pathStr];
            SFSpeechURLRecognitionRequest *request = [[SFSpeechURLRecognitionRequest alloc] initWithURL:fileUrl];
            request.shouldReportPartialResults = NO;
            if (recognizer.supportsOnDeviceRecognition) {
                request.requiresOnDeviceRecognition = YES;
            }

            HUDOneShotGate *speechGate = [[HUDOneShotGate alloc] init];
            __block NSString *finalText = nil;
            __block NSString *errMsg = nil;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);

            SFSpeechRecognitionTask *task = [recognizer recognitionTaskWithRequest:request resultHandler:^(SFSpeechRecognitionResult * _Nullable result, NSError * _Nullable error) {
                bool shouldSignal = false;
                @synchronized (speechGate) {
                    if (speechGate->finished) {
                        return;
                    }
                    if (error != nil) {
                        speechGate->finished = true;
                        errMsg = error.localizedDescription ?: @"Speech recognition error";
                        shouldSignal = true;
                    } else if (result != nil && result.isFinal) {
                        speechGate->finished = true;
                        finalText = result.bestTranscription.formattedString ?: @"";
                        shouldSignal = true;
                    }
                }
                if (shouldSignal) {
                    dispatch_semaphore_signal(sem);
                }
            }];
            if (task == nil) {
                return strdup("{\"ok\":false,\"error\":\"Failed to start macOS Speech Recognition task\"}");
            }

            long timedOut = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(15 * NSEC_PER_SEC)));
            if (timedOut != 0) {
                @synchronized (speechGate) {
                    speechGate->finished = true;
                }
                [task cancel];
                return strdup("{\"ok\":false,\"error\":\"macOS Speech Recognition timed out\"}");
            }

            NSString *resolvedText = nil;
            NSString *resolvedErr = nil;
            @synchronized (speechGate) {
                resolvedText = finalText;
                resolvedErr = errMsg;
            }

            NSMutableDictionary *payload = [NSMutableDictionary dictionary];
            if (resolvedErr != nil && (resolvedText == nil || resolvedText.length == 0)) {
                payload[@"ok"] = @NO;
                payload[@"error"] = resolvedErr;
            } else {
                payload[@"ok"] = @YES;
                payload[@"text"] = resolvedText ?: @"";
            }

            NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
            if (!jsonData) {
                return strdup("{\"ok\":false,\"error\":\"failed to serialize transcription result\"}");
            }
            NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
            const char *utf8 = [jsonStr UTF8String];
            return utf8 ? strdup(utf8) : NULL;
        }
    }

    return strdup("{\"ok\":false,\"error\":\"macOS 10.15+ required for Speech.framework\"}");
}

// Activates the given target app PID (if > 0 and not our own process) so keyboard focus returns
// to its focused input box (e.g. when the user clicks the Dictate button inside the HUD).
bool hud_macos_activate_pid(int32_t target_pid) {
    if (target_pid <= 0 || target_pid == (int32_t)getpid()) {
        return false;
    }
    @autoreleasepool {
        NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)target_pid];
        if (app == nil) {
            return false;
        }
        if (app.isActive) {
            return true;
        }
        __block BOOL activated = NO;
        dispatch_block_t activateBlock = ^{
            activated = [app activateWithOptions:NSApplicationActivateIgnoringOtherApps];
        };
        if ([NSThread isMainThread]) {
            activateBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), activateBlock);
        }
        return activated ? true : false;
    }
}

// Raises a specific window belonging to `target_pid` whose AX title (or AX document path)
// contains `title_contains` (case-insensitive), unminimizing if needed, making it AXMain,
// performing AXRaise, and activating the owning app. Returns `true` only if a matching window
// was found and raised.
bool hud_macos_focus_window_by_title(int32_t target_pid, const char *title_contains) {
    if (target_pid <= 0 || target_pid == (int32_t)getpid()) {
        return false;
    }
    if (title_contains == NULL || title_contains[0] == '\0') {
        return hud_macos_activate_pid(target_pid);
    }
    @autoreleasepool {
        NSString *rawNeedle = [NSString stringWithUTF8String:title_contains];
        NSString *needle = [rawNeedle stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (needle.length == 0) {
            return hud_macos_activate_pid(target_pid);
        }

        AXUIElementRef app = AXUIElementCreateApplication((pid_t)target_pid);
        if (!app) {
            return false;
        }
        AXUIElementSetMessagingTimeout(app, 0.25f);

        CFTypeRef winsRef = NULL;
        AXError err = AXUIElementCopyAttributeValue(app, kAXWindowsAttribute, &winsRef);
        if (err != kAXErrorSuccess || winsRef == NULL || CFGetTypeID(winsRef) != CFArrayGetTypeID()) {
            if (winsRef != NULL) CFRelease(winsRef);
            CFRelease(app);
            return false;
        }

        CFArrayRef wins = (CFArrayRef)winsRef;
        CFIndex winCount = MIN(CFArrayGetCount(wins), 32);
        bool matched = false;

        for (CFIndex i = 0; i < winCount; i++) {
            CFTypeRef item = CFArrayGetValueAtIndex(wins, i);
            if (item == NULL || CFGetTypeID(item) != AXUIElementGetTypeID()) {
                continue;
            }
            AXUIElementRef win = (AXUIElementRef)item;
            AXUIElementSetMessagingTimeout(win, 0.15f);

            NSString *title = copyAXStringAttr(win, kAXTitleAttribute) ?: @"";
            BOOL isMatch = (title.length > 0 && [title localizedCaseInsensitiveContainsString:needle]);
            if (!isMatch) {
                NSString *doc = copyAXStringAttr(win, kAXDocumentAttribute) ?: @"";
                isMatch = (doc.length > 0 && [doc localizedCaseInsensitiveContainsString:needle]);
            }
            if (!isMatch) {
                continue;
            }

            CFTypeRef minRef = NULL;
            if (AXUIElementCopyAttributeValue(win, kAXMinimizedAttribute, &minRef) == kAXErrorSuccess && minRef != NULL) {
                if (CFGetTypeID(minRef) == CFBooleanGetTypeID() && CFBooleanGetValue((CFBooleanRef)minRef)) {
                    AXUIElementSetAttributeValue(win, kAXMinimizedAttribute, kCFBooleanFalse);
                }
                CFRelease(minRef);
            }

            AXUIElementSetAttributeValue(win, kAXMainAttribute, kCFBooleanTrue);
            AXUIElementPerformAction(win, kAXRaiseAction);
            matched = true;
            break;
        }

        CFRelease(winsRef);
        CFRelease(app);

        if (!matched) {
            return false;
        }
        return hud_macos_activate_pid(target_pid);
    }
}

// Magic `kCGEventSourceUserData` tag stamped on every synthetic keyboard CGEvent emitted by
// Computer HUD so our global NSEvent key monitor never miscounts HUD-injected Backspace/Return
// keystrokes as manual user edits or manual submits.
static const int64_t kHudSyntheticKeyEventTag = 0x43485544LL; // 'CHUD'

// Activates `target_pid` (when > 0 and not self) and verifies it became frontmost so callers
// never post destructive keystrokes (Cmd+V, Backspace, Return) to an unrelated foreground app.
static bool hud_macos_activate_target_pid(int32_t target_pid, useconds_t settle_us) {
    if (target_pid <= 0 || target_pid == (int32_t)getpid()) {
        return true;
    }
    NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)target_pid];
    if (app == nil || app.terminated) {
        return false;
    }
    if (!app.isActive) {
        __block BOOL activated = NO;
        dispatch_block_t activateBlock = ^{
            activated = [app activateWithOptions:NSApplicationActivateIgnoringOtherApps];
        };
        if ([NSThread isMainThread]) {
            activateBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), activateBlock);
        }
        if (!activated) {
            return false;
        }
        if (settle_us > 0) {
            usleep(settle_us);
        }
        NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
        if (!app.isActive && (front == nil || front.processIdentifier != (pid_t)target_pid)) {
            return false;
        }
    }
    return true;
}

// Activates the given target app PID (if > 0) and posts Cmd+V (+ optional Enter) into its focused field.
// Requires Accessibility permission (AXIsProcessTrusted); returns false if permission is missing.
bool hud_macos_paste_to_pid(int32_t target_pid, bool press_enter) {
    if (!AXIsProcessTrusted()) {
        return false;
    }

    @autoreleasepool {
        if (!hud_macos_activate_target_pid(target_pid, 130000)) {
            return false;
        }

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStatePrivate);
        if (!source) {
            return false;
        }
        CGEventSourceSetUserData(source, kHudSyntheticKeyEventTag);

        // Keycode 9 = 'V' on US ANSI layout
        CGEventRef vDown = CGEventCreateKeyboardEvent(source, (CGKeyCode)9, true);
        CGEventRef vUp = CGEventCreateKeyboardEvent(source, (CGKeyCode)9, false);
        if (!vDown || !vUp) {
            if (vDown) CFRelease(vDown);
            if (vUp) CFRelease(vUp);
            CFRelease(source);
            return false;
        }
        CGEventSetFlags(vDown, kCGEventFlagMaskCommand);
        CGEventSetFlags(vUp, kCGEventFlagMaskCommand);
        CGEventPost(kCGHIDEventTap, vDown);
        CGEventPost(kCGHIDEventTap, vUp);
        CFRelease(vDown);
        CFRelease(vUp);

        if (press_enter) {
            usleep(90000); // 90ms so app completes paste before Enter
            // Keycode 36 = Return
            CGEventRef retDown = CGEventCreateKeyboardEvent(source, (CGKeyCode)36, true);
            CGEventRef retUp = CGEventCreateKeyboardEvent(source, (CGKeyCode)36, false);
            if (retDown && retUp) {
                CGEventPost(kCGHIDEventTap, retDown);
                CGEventPost(kCGHIDEventTap, retUp);
            }
            if (retDown) CFRelease(retDown);
            if (retUp) CFRelease(retUp);
        }

        CFRelease(source);
        return true;
    }
}

// Moves cursor to logical screen point (x, y) and performs a left (button=0) or right (button=1)
// click (`click_count` = 1 or 2). Activates `target_pid` first when > 0 and not self.
bool hud_macos_click_point(
    int32_t target_pid,
    double x,
    double y,
    int32_t button,
    int32_t click_count
) {
    if (!AXIsProcessTrusted()) {
        return false;
    }
    if (!isfinite(x) || !isfinite(y)) {
        return false;
    }

    @autoreleasepool {
        if (target_pid > 0 && target_pid != (int32_t)getpid()) {
            NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)target_pid];
            if (app != nil && !app.isActive) {
                dispatch_block_t activateBlock = ^{
                    [app activateWithOptions:NSApplicationActivateIgnoringOtherApps];
                };
                if ([NSThread isMainThread]) {
                    activateBlock();
                } else {
                    dispatch_sync(dispatch_get_main_queue(), activateBlock);
                }
                usleep(80000);
            }
        }

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        if (!source) {
            return false;
        }

        CGPoint pt = CGPointMake(x, y);
        CGEventType downType = (button == 1) ? kCGEventRightMouseDown : kCGEventLeftMouseDown;
        CGEventType upType = (button == 1) ? kCGEventRightMouseUp : kCGEventLeftMouseUp;
        CGMouseButton cgBtn = (button == 1) ? kCGMouseButtonRight : kCGMouseButtonLeft;
        int count = (click_count >= 2 && button == 0) ? 2 : 1;

        CGEventRef move = CGEventCreateMouseEvent(source, kCGEventMouseMoved, pt, cgBtn);
        if (move) {
            CGEventPost(kCGHIDEventTap, move);
            CFRelease(move);
            usleep(18000);
        }

        for (int i = 1; i <= count; i++) {
            CGEventRef down = CGEventCreateMouseEvent(source, downType, pt, cgBtn);
            CGEventRef up = CGEventCreateMouseEvent(source, upType, pt, cgBtn);
            if (!down || !up) {
                if (down) CFRelease(down);
                if (up) CFRelease(up);
                CFRelease(source);
                return false;
            }
            CGEventSetIntegerValueField(down, kCGMouseEventClickState, i);
            CGEventSetIntegerValueField(up, kCGMouseEventClickState, i);
            CGEventPost(kCGHIDEventTap, down);
            usleep(12000);
            CGEventPost(kCGHIDEventTap, up);
            CFRelease(down);
            CFRelease(up);
            if (i < count) {
                usleep(35000);
            }
        }

        CFRelease(source);
        return true;
    }
}

// Moves cursor to logical screen point (x, y) and posts a vertical scroll wheel event
// (`delta_y > 0` scrolls up, `delta_y < 0` scrolls down in line units).
bool hud_macos_scroll_at_point(
    int32_t target_pid,
    double x,
    double y,
    int32_t delta_y
) {
    if (!AXIsProcessTrusted()) {
        return false;
    }
    if (!isfinite(x) || !isfinite(y) || delta_y == 0) {
        return false;
    }

    @autoreleasepool {
        if (target_pid > 0 && target_pid != (int32_t)getpid()) {
            NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:(pid_t)target_pid];
            if (app != nil && !app.isActive) {
                dispatch_block_t activateBlock = ^{
                    [app activateWithOptions:NSApplicationActivateIgnoringOtherApps];
                };
                if ([NSThread isMainThread]) {
                    activateBlock();
                } else {
                    dispatch_sync(dispatch_get_main_queue(), activateBlock);
                }
                usleep(70000);
            }
        }

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        if (!source) {
            return false;
        }

        CGPoint pt = CGPointMake(x, y);
        CGEventRef move = CGEventCreateMouseEvent(source, kCGEventMouseMoved, pt, kCGMouseButtonLeft);
        if (move) {
            CGEventPost(kCGHIDEventTap, move);
            CFRelease(move);
            usleep(15000);
        }

        CGEventRef scroll = CGEventCreateScrollWheelEvent(
            source,
            kCGScrollEventUnitLine,
            1,
            delta_y
        );
        if (!scroll) {
            CFRelease(source);
            return false;
        }
        CGEventPost(kCGHIDEventTap, scroll);
        CFRelease(scroll);
        CFRelease(source);
        return true;
    }
}

// Posts Return (or Cmd+Return when `use_cmd_enter` is true) to the target PID.
// When `background_only` is true, posts directly to `target_pid` via `CGEventPostToPid` without
// activating the window or touching the currently focused app (used for context-switch acceleration).
bool hud_macos_press_submit_key_to_pid(int32_t target_pid, bool use_cmd_enter, bool background_only) {
    if (!AXIsProcessTrusted()) {
        return false;
    }
    if (background_only && (target_pid <= 0 || target_pid == (int32_t)getpid())) {
        return false;
    }

    @autoreleasepool {
        if (!background_only && !hud_macos_activate_target_pid(target_pid, 60000)) {
            return false;
        }

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStatePrivate);
        if (!source) {
            return false;
        }
        CGEventSourceSetUserData(source, kHudSyntheticKeyEventTag);

        if (!background_only) {
            usleep(35000); // Allow Electron/Chromium input fields to flush recent typed characters
        }

        // Keycode 36 = Return on US ANSI layout
        CGEventRef retDown = CGEventCreateKeyboardEvent(source, (CGKeyCode)36, true);
        CGEventRef retUp = CGEventCreateKeyboardEvent(source, (CGKeyCode)36, false);
        if (!retDown || !retUp) {
            if (retDown) CFRelease(retDown);
            if (retUp) CFRelease(retUp);
            CFRelease(source);
            return false;
        }
        CGEventFlags flags = use_cmd_enter ? kCGEventFlagMaskCommand : 0;
        CGEventSetFlags(retDown, flags);
        CGEventSetFlags(retUp, flags);

        if (background_only) {
            CGEventPostToPid((pid_t)target_pid, retDown);
            usleep(10000);
            CGEventPostToPid((pid_t)target_pid, retUp);
        } else {
            CGEventPost(kCGHIDEventTap, retDown);
            usleep(8000);
            CGEventPost(kCGHIDEventTap, retUp);
        }

        CFRelease(retDown);
        CFRelease(retUp);
        CFRelease(source);
        return true;
    }
}

// Activates target_pid (if not already active), optionally sends `backspace_count` Backspace
// keystrokes (kVK_Delete = 51) to replace a revised live-dictation suffix, and types UTF-8 text
// directly via CGEventKeyboardSetUnicodeString using a private event source so currently held
// physical modifiers (such as Option during Push-to-Talk) do not corrupt injected events.
// Does NOT touch the user's clipboard. Returns false if Accessibility permission is missing.
bool hud_macos_replace_tail_to_pid(int32_t target_pid, uint32_t backspace_count, const char *utf8_text) {
    if (!AXIsProcessTrusted()) {
        return false;
    }
    bool hasText = (utf8_text != NULL && utf8_text[0] != '\0');
    if (backspace_count == 0 && !hasText) {
        return true;
    }

    @autoreleasepool {
        NSString *text = hasText ? [NSString stringWithUTF8String:utf8_text] : @"";
        if (hasText && text == nil) {
            return false;
        }

        if (!hud_macos_activate_target_pid(target_pid, 120000)) {
            return false;
        }

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStatePrivate);
        if (!source) {
            return false;
        }
        CGEventSourceSetUserData(source, kHudSyntheticKeyEventTag);

        // 1. Delete divergent suffix characters (only characters typed by this dictation session).
        // Keycode 51 = kVK_Delete (Backspace) on macOS.
        // Use 4ms per backspace + 16ms (one 60Hz Chromium/Electron frame) settle pause before
        // typing replacement text so Orca/Chrome/VS Code/Slack never reorder Backspace vs Unicode CGEvents.
        for (uint32_t i = 0; i < backspace_count; i++) {
            CGEventRef delDown = CGEventCreateKeyboardEvent(source, (CGKeyCode)51, true);
            CGEventRef delUp = CGEventCreateKeyboardEvent(source, (CGKeyCode)51, false);
            if (delDown && delUp) {
                CGEventSetFlags(delDown, 0);
                CGEventSetFlags(delUp, 0);
                CGEventPost(kCGHIDEventTap, delDown);
                CGEventPost(kCGHIDEventTap, delUp);
            }
            if (delDown) CFRelease(delDown);
            if (delUp) CFRelease(delUp);
            usleep(4000);
        }

        if (backspace_count > 0 && text.length > 0) {
            usleep(16000);
        }

        // 2. Type replacement / appended UTF-8 text in small chunks.
        NSUInteger len = text.length;
        NSUInteger idx = 0;
        enum { kChunkSize = 8 };
        UniChar buf[kChunkSize];

        while (idx < len) {
            unichar ch = [text characterAtIndex:idx];
            if (ch == '\n' || ch == '\r') {
                CGEventRef retDown = CGEventCreateKeyboardEvent(source, (CGKeyCode)36, true);
                CGEventRef retUp = CGEventCreateKeyboardEvent(source, (CGKeyCode)36, false);
                if (retDown && retUp) {
                    CGEventSetFlags(retDown, 0);
                    CGEventSetFlags(retUp, 0);
                    CGEventPost(kCGHIDEventTap, retDown);
                    CGEventPost(kCGHIDEventTap, retUp);
                }
                if (retDown) CFRelease(retDown);
                if (retUp) CFRelease(retUp);
                // Treat CRLF (\r\n) as a single Return keystroke.
                if (ch == '\r' && idx + 1 < len && [text characterAtIndex:(idx + 1)] == '\n') {
                    idx += 2;
                } else {
                    idx += 1;
                }
                usleep(2000);
                continue;
            }

            NSUInteger count = 0;
            while (idx + count < len && count < kChunkSize) {
                unichar nextCh = [text characterAtIndex:(idx + count)];
                if (nextCh == '\n' || nextCh == '\r') {
                    break;
                }
                // Do not split a UTF-16 surrogate pair across chunk boundaries.
                if (count == kChunkSize - 1 && nextCh >= 0xD800 && nextCh <= 0xDBFF) {
                    break;
                }
                buf[count] = nextCh;
                count += 1;
            }

            if (count == 0) {
                idx += 1;
                continue;
            }

            CGEventRef keyDown = CGEventCreateKeyboardEvent(source, (CGKeyCode)0, true);
            CGEventRef keyUp = CGEventCreateKeyboardEvent(source, (CGKeyCode)0, false);
            if (keyDown && keyUp) {
                CGEventSetFlags(keyDown, 0);
                CGEventSetFlags(keyUp, 0);
                CGEventKeyboardSetUnicodeString(keyDown, (UniCharCount)count, buf);
                CGEventPost(kCGHIDEventTap, keyDown);
                CGEventPost(kCGHIDEventTap, keyUp);
            }
            if (keyDown) CFRelease(keyDown);
            if (keyUp) CFRelease(keyUp);

            idx += count;
            if (idx < len) {
                usleep(1500);
            }
        }

        CFRelease(source);
        return true;
    }
}

bool hud_macos_type_text_to_pid(int32_t target_pid, const char *utf8_text) {
    if (utf8_text == NULL || utf8_text[0] == '\0') {
        return false;
    }
    return hud_macos_replace_tail_to_pid(target_pid, 0, utf8_text);
}

// Returns seconds elapsed since the most recent physical keyboard or mouse click HID event.
// Used by live-dictation pause polish to detect if the user pressed Enter, Backspace, or clicked
// elsewhere after our last injected keystroke so pause-polish never clobbers manual user input.
double hud_macos_seconds_since_last_user_input(void) {
    CFTimeInterval keyDown = CGEventSourceSecondsSinceLastEventType(
        kCGEventSourceStateHIDSystemState, kCGEventKeyDown);
    CFTimeInterval leftClick = CGEventSourceSecondsSinceLastEventType(
        kCGEventSourceStateHIDSystemState, kCGEventLeftMouseDown);
    CFTimeInterval rightClick = CGEventSourceSecondsSinceLastEventType(
        kCGEventSourceStateHIDSystemState, kCGEventRightMouseDown);
    CFTimeInterval minIdle = keyDown;
    if (leftClick < minIdle) {
        minIdle = leftClick;
    }
    if (rightClick < minIdle) {
        minIdle = rightClick;
    }
    return (double)minIdle;
}

// Returns seconds elapsed since the most recent physical keyboard press or scroll wheel HID event.
// Used by Anchor Pill Smart Reading Mode to suppress copy/edit/scroll flashes without requiring
// Input Monitoring permission.
double hud_macos_seconds_since_last_keyboard_or_scroll(void) {
    CFTimeInterval keyDown = CGEventSourceSecondsSinceLastEventType(
        kCGEventSourceStateHIDSystemState, kCGEventKeyDown);
    CFTimeInterval scroll = CGEventSourceSecondsSinceLastEventType(
        kCGEventSourceStateHIDSystemState, kCGEventScrollWheel);
    return (double)(keyDown < scroll ? keyDown : scroll);
}

// Writes the current global mouse cursor coordinates in top-left Accessibility screen space.
bool hud_macos_cursor_ax_position(double *out_x, double *out_y) {
    if (out_x == NULL || out_y == NULL) {
        return false;
    }
    NSPoint loc = [NSEvent mouseLocation];
    double primaryH = CGDisplayBounds(CGMainDisplayID()).size.height;
    *out_x = (double)loc.x;
    *out_y = primaryH - (double)loc.y;
    return true;
}

// Copies UTF-8 text directly onto the macOS general pasteboard (~0.1ms vs ~20ms spawning pbcopy).
bool hud_macos_copy_text_to_clipboard(const uint8_t *utf8_bytes, size_t len) {
    if (utf8_bytes == NULL && len > 0) {
        return false;
    }

    @autoreleasepool {
        NSString *str = len == 0
            ? @""
            : [[NSString alloc] initWithBytes:utf8_bytes length:len encoding:NSUTF8StringEncoding];
        if (str == nil) {
            return false;
        }

        __block BOOL ok = NO;
        dispatch_block_t copyBlock = ^{
            NSPasteboard *pb = [NSPasteboard generalPasteboard];
            [pb clearContents];
            ok = [pb setString:str forType:NSPasteboardTypeString];
        };

        if ([NSThread isMainThread]) {
            copyBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), copyBlock);
        }
        return ok ? true : false;
    }
}

// Copies UTF-8 text onto the macOS general pasteboard tagged with standard Transient +
// AutoGenerated markers (nspasteboard.org convention) so clipboard history managers
// (Raycast, Maccy, Paste, 1Password) ignore synthetic paste-transport writes.
bool hud_macos_copy_text_to_clipboard_transient(const uint8_t *utf8_bytes, size_t len) {
    if (utf8_bytes == NULL && len > 0) {
        return false;
    }

    @autoreleasepool {
        NSString *str = len == 0
            ? @""
            : [[NSString alloc] initWithBytes:utf8_bytes length:len encoding:NSUTF8StringEncoding];
        if (str == nil) {
            return false;
        }

        __block BOOL ok = NO;
        dispatch_block_t copyBlock = ^{
            NSPasteboard *pb = [NSPasteboard generalPasteboard];
            [pb clearContents];
            ok = [pb setString:str forType:NSPasteboardTypeString];
            if (ok) {
                NSData *empty = [NSData data];
                [pb setData:empty forType:@"org.nspasteboard.TransientType"];
                [pb setData:empty forType:@"org.nspasteboard.AutoGeneratedType"];
            }
        };

        if ([NSThread isMainThread]) {
            copyBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), copyBlock);
        }
        return ok ? true : false;
    }
}

static bool hud_ax_element_has_dom_class(AXUIElementRef el, NSString *targetClass) {
    if (!el || !targetClass) return false;
    CFTypeRef clsRef = NULL;
    if (AXUIElementCopyAttributeValue(el, CFSTR("AXDOMClassList"), &clsRef) != kAXErrorSuccess || clsRef == NULL) {
        return false;
    }
    bool matched = false;
    if (CFGetTypeID(clsRef) == CFArrayGetTypeID()) {
        NSArray *arr = (__bridge NSArray *)clsRef;
        for (id item in arr) {
            if ([item isKindOfClass:[NSString class]] && [(NSString *)item isEqualToString:targetClass]) {
                matched = true;
                break;
            }
        }
    }
    CFRelease(clsRef);
    return matched;
}

static bool hud_ax_copy_element_rect(AXUIElementRef el, CGRect *outRect) {
    if (!el || !outRect) return false;
    CFTypeRef posRef = NULL;
    CFTypeRef sizeRef = NULL;
    if (AXUIElementCopyAttributeValue(el, kAXPositionAttribute, &posRef) != kAXErrorSuccess || posRef == NULL) {
        return false;
    }
    if (AXUIElementCopyAttributeValue(el, kAXSizeAttribute, &sizeRef) != kAXErrorSuccess || sizeRef == NULL) {
        CFRelease(posRef);
        return false;
    }
    CGPoint pt = CGPointZero;
    CGSize sz = CGSizeZero;
    bool ok = CFGetTypeID(posRef) == AXValueGetTypeID() &&
              CFGetTypeID(sizeRef) == AXValueGetTypeID() &&
              AXValueGetValue((AXValueRef)posRef, kAXValueCGPointType, &pt) &&
              AXValueGetValue((AXValueRef)sizeRef, kAXValueCGSizeType, &sz) &&
              isfinite(pt.x) && isfinite(pt.y) && isfinite(sz.width) && isfinite(sz.height) &&
              sz.width > 10.0 && sz.height > 10.0;
    CFRelease(posRef);
    CFRelease(sizeRef);
    if (ok) {
        *outRect = CGRectMake(pt.x, pt.y, sz.width, sz.height);
    }
    return ok;
}

// Finds the app's Cmd+C ("Copy") menu item via AXMenuBar (locale-agnostic: matches CmdChar == "C"
// with zero extra modifiers). Returns a retained AXUIElementRef (caller must CFRelease) or NULL.
static AXUIElementRef hud_ax_find_copy_menu_item(AXUIElementRef app, bool *outEnabled) {
    if (outEnabled) *outEnabled = false;
    if (!app) return NULL;
    CFTypeRef mbRef = NULL;
    if (AXUIElementCopyAttributeValue(app, kAXMenuBarAttribute, &mbRef) != kAXErrorSuccess || mbRef == NULL) {
        return NULL;
    }
    AXUIElementRef mb = (AXUIElementRef)mbRef;
    AXUIElementSetMessagingTimeout(mb, 0.04f);
    CFTypeRef barChildrenRef = NULL;
    if (AXUIElementCopyAttributeValue(mb, kAXChildrenAttribute, &barChildrenRef) != kAXErrorSuccess || barChildrenRef == NULL) {
        CFRelease(mb);
        return NULL;
    }
    AXUIElementRef found = NULL;
    if (CFGetTypeID(barChildrenRef) == CFArrayGetTypeID()) {
        NSArray *topItems = (__bridge NSArray *)barChildrenRef;
        // Skip index 0 (Apple menu) and scan up to 6 top-level menus (Edit is typically index 2).
        NSUInteger maxMenus = MIN(topItems.count, (NSUInteger)7);
        for (NSUInteger pass = 0; pass < 2 && found == NULL; pass++) {
            for (NSUInteger i = 1; i < maxMenus && found == NULL; i++) {
                AXUIElementRef barItem = (__bridge AXUIElementRef)topItems[i];
                NSString *barTitle = copyAXStringAttr(barItem, kAXTitleAttribute);
                bool isEditMenu = barTitle && [barTitle caseInsensitiveCompare:@"Edit"] == NSOrderedSame;
                if ((pass == 0 && !isEditMenu) || (pass == 1 && isEditMenu)) {
                    continue;
                }
                CFTypeRef subRef = NULL;
                if (AXUIElementCopyAttributeValue(barItem, kAXChildrenAttribute, &subRef) != kAXErrorSuccess || subRef == NULL) {
                    continue;
                }
                if (CFGetTypeID(subRef) == CFArrayGetTypeID()) {
                    NSArray *subMenus = (__bridge NSArray *)subRef;
                    if (subMenus.count > 0) {
                        AXUIElementRef menu = (__bridge AXUIElementRef)subMenus[0];
                        CFTypeRef menuItemsRef = NULL;
                        if (AXUIElementCopyAttributeValue(menu, kAXChildrenAttribute, &menuItemsRef) == kAXErrorSuccess && menuItemsRef != NULL) {
                            if (CFGetTypeID(menuItemsRef) == CFArrayGetTypeID()) {
                                NSArray *menuItems = (__bridge NSArray *)menuItemsRef;
                                for (id miObj in menuItems) {
                                    AXUIElementRef mi = (__bridge AXUIElementRef)miObj;
                                    NSString *cmdChar = copyAXStringAttr(mi, CFSTR("AXMenuItemCmdChar"));
                                    if (!cmdChar || [cmdChar caseInsensitiveCompare:@"C"] != NSOrderedSame) {
                                        continue;
                                    }
                                    CFTypeRef modRef = NULL;
                                    int64_t mods = 0;
                                    if (AXUIElementCopyAttributeValue(mi, CFSTR("AXMenuItemCmdModifiers"), &modRef) == kAXErrorSuccess && modRef != NULL) {
                                        if (CFGetTypeID(modRef) == CFNumberGetTypeID()) {
                                            CFNumberGetValue((CFNumberRef)modRef, kCFNumberSInt64Type, &mods);
                                        }
                                        CFRelease(modRef);
                                    }
                                    // mods == 0 means plain Cmd+C (no Shift/Option/Control).
                                    if (mods != 0) {
                                        continue;
                                    }
                                    BOOL hasEn = NO;
                                    BOOL en = hud_ax_bool_attr(mi, kAXEnabledAttribute, &hasEn);
                                    if (outEnabled) *outEnabled = (!hasEn || en);
                                    CFRetain(mi);
                                    found = mi;
                                    break;
                                }
                            }
                            CFRelease(menuItemsRef);
                        }
                    }
                }
                CFRelease(subRef);
            }
        }
    }
    CFRelease(barChildrenRef);
    CFRelease(mb);
    return found;
}

// Fast (<3ms) check whether `(down_x, down_y) -> (up_x, up_y)` occurred strictly inside a canvas
// or GPU-rendered terminal pane that does not expose `AXSelectedText` (e.g. xterm.js in Orca,
// VS Code, Cursor, or standalone GPU terminals like Ghostty, Alacritty, Kitty, WezTerm).
// Excludes scrollbars, titlebars, pane headers, and dividers. Never touches the clipboard.
bool hud_ax_canvas_terminal_selection_surface(
    int32_t pid,
    double down_x,
    double down_y,
    double up_x,
    double up_y
) {
    if (pid <= 0 || pid == (int32_t)getpid() || !AXIsProcessTrusted() || IsSecureEventInputEnabled()) {
        return false;
    }

    @autoreleasepool {
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)pid);
        if (!app) return false;
        AXUIElementSetMessagingTimeout(app, 0.05f);
        hud_ax_ensure_manual_accessibility_for_pid(app, pid);

        // Case A: Embedded xterm.js terminal (Orca, VS Code, Cursor, Windsurf, Hyper, etc.).
        CFTypeRef focusedRef = NULL;
        if (AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute, &focusedRef) == kAXErrorSuccess && focusedRef != NULL) {
            AXUIElementRef focused = (AXUIElementRef)focusedRef;
            AXUIElementSetMessagingTimeout(focused, 0.04f);
            bool isXtermInput = hud_ax_element_has_dom_class(focused, @"xterm-helper-textarea");
            if (!isXtermInput) {
                NSString *desc = copyAXStringAttr(focused, kAXDescriptionAttribute);
                isXtermInput = desc && [desc isEqualToString:@"Terminal input"];
            }
            if (isXtermInput) {
                AXUIElementRef cur = focused;
                CFRetain(cur);
                CGRect screenRect = CGRectZero;
                bool foundScreen = false;
                for (int depth = 0; depth < 5 && cur != NULL; depth++) {
                    if (hud_ax_element_has_dom_class(cur, @"xterm-screen")) {
                        foundScreen = hud_ax_copy_element_rect(cur, &screenRect);
                        break;
                    }
                    CFTypeRef parentRef = NULL;
                    if (AXUIElementCopyAttributeValue(cur, kAXParentAttribute, &parentRef) == kAXErrorSuccess &&
                        parentRef != NULL && CFGetTypeID(parentRef) == AXUIElementGetTypeID()) {
                        CFRelease(cur);
                        cur = (AXUIElementRef)parentRef;
                        AXUIElementSetMessagingTimeout(cur, 0.03f);
                    } else {
                        if (parentRef) CFRelease(parentRef);
                        break;
                    }
                }
                if (cur) CFRelease(cur);
                CFRelease(focused);
                CFRelease(app);
                if (!foundScreen) return false;
                CGPoint pDown = CGPointMake((CGFloat)down_x, (CGFloat)down_y);
                CGPoint pUp = CGPointMake((CGFloat)up_x, (CGFloat)up_y);
                return CGRectContainsPoint(screenRect, pDown) && CGRectContainsPoint(screenRect, pUp);
            }
            CFRelease(focused);
        }

        // Case B: Standalone GPU terminal (Ghostty, Alacritty, Kitty, WezTerm, etc.) when AXSelectedText
        // was empty. Require Copy menu item not explicitly disabled, and both gesture endpoints inside
        // the focused window's inner content area (excluding titlebar, resize borders, and scrollbar).
        if (!hud_pid_is_terminal_app(pid)) {
            CFRelease(app);
            return false;
        }
        bool copyEnabled = true;
        AXUIElementRef copyItem = hud_ax_find_copy_menu_item(app, &copyEnabled);
        if (copyItem != NULL) {
            CFRelease(copyItem);
            if (!copyEnabled) {
                CFRelease(app);
                return false;
            }
        }
        CFTypeRef winRef = NULL;
        bool insideContent = false;
        if (AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute, &winRef) == kAXErrorSuccess && winRef != NULL) {
            CGRect winRect = CGRectZero;
            if (hud_ax_copy_element_rect((AXUIElementRef)winRef, &winRect) &&
                winRect.size.width > 80.0 && winRect.size.height > 80.0) {
                CGRect contentRect = CGRectMake(
                    winRect.origin.x + 16.0,
                    winRect.origin.y + 34.0,
                    winRect.size.width - 32.0,
                    winRect.size.height - 50.0
                );
                insideContent = CGRectContainsPoint(contentRect, CGPointMake((CGFloat)down_x, (CGFloat)down_y)) &&
                                CGRectContainsPoint(contentRect, CGPointMake((CGFloat)up_x, (CGFloat)up_y));
            }
            CFRelease(winRef);
        }
        CFRelease(app);
        return insideContent;
    }
}

static void hud_post_synthetic_cmd_c(int32_t target_pid, bool to_pid_only) {
    CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
    if (!source) return;
    CGEventSourceSetUserData(source, kHudSyntheticKeyEventTag);
    // US ANSI keycode 8 == 'C'
    CGEventRef down = CGEventCreateKeyboardEvent(source, (CGKeyCode)8, true);
    CGEventRef up = CGEventCreateKeyboardEvent(source, (CGKeyCode)8, false);
    if (down && up) {
        CGEventSetFlags(down, kCGEventFlagMaskCommand);
        CGEventSetFlags(up, kCGEventFlagMaskCommand);
        if (to_pid_only) {
            CGEventPostToPid((pid_t)target_pid, down);
            usleep(8000);
            CGEventPostToPid((pid_t)target_pid, up);
        } else {
            CGEventPost(kCGHIDEventTap, down);
            usleep(8000);
            CGEventPost(kCGHIDEventTap, up);
        }
    }
    if (down) CFRelease(down);
    if (up) CFRelease(up);
    CFRelease(source);
}

static bool hud_poll_pasteboard_change(NSInteger beforeCount, int maxPolls) {
    for (int i = 0; i < maxPolls; i++) {
        usleep(8000);
        __block NSInteger cur = beforeCount;
        dispatch_block_t readCount = ^{
            cur = [[NSPasteboard generalPasteboard] changeCount];
        };
        if ([NSThread isMainThread]) {
            readCount();
        } else {
            dispatch_sync(dispatch_get_main_queue(), readCount);
        }
        if (cur != beforeCount) {
            return true;
        }
    }
    return false;
}

// Lazily extracts the exact selected text from `target_pid` ONLY when the user explicitly clicks
// Explain on a canvas/GPU terminal selection. Snapshots all pasteboard items, triggers Copy
// (AXPressAction on Edit->Copy -> CGEventPostToPid Cmd+C -> brief activate + Cmd+C), reads the
// copied UTF-8 string, and immediately restores the user's previous pasteboard tagged transient.
char *hud_macos_copy_selected_text_from_pid(int32_t target_pid) {
    if (target_pid <= 0 || target_pid == (int32_t)getpid() || !AXIsProcessTrusted() || IsSecureEventInputEnabled()) {
        return NULL;
    }

    @autoreleasepool {
        __block NSMutableArray<NSDictionary<NSPasteboardType, NSData *> *> *savedItems = [NSMutableArray array];
        __block NSInteger beforeCount = 0;
        dispatch_block_t snapshotBlock = ^{
            NSPasteboard *pb = [NSPasteboard generalPasteboard];
            beforeCount = [pb changeCount];
            for (NSPasteboardItem *item in pb.pasteboardItems) {
                NSMutableDictionary<NSPasteboardType, NSData *> *dict = [NSMutableDictionary dictionary];
                for (NSPasteboardType type in item.types) {
                    if ([type isEqualToString:@"org.nspasteboard.TransientType"] ||
                        [type isEqualToString:@"org.nspasteboard.AutoGeneratedType"]) {
                        continue;
                    }
                    NSData *data = [item dataForType:type];
                    if (data != nil) {
                        dict[type] = data;
                    }
                }
                if (dict.count > 0) {
                    [savedItems addObject:dict];
                }
            }
        };
        if ([NSThread isMainThread]) {
            snapshotBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), snapshotBlock);
        }

        bool changed = false;

        // Tier 1: AXPressAction on Edit -> Copy (Cmd+C) menu item (silent, no focus steal).
        AXUIElementRef app = AXUIElementCreateApplication((pid_t)target_pid);
        if (app != NULL) {
            AXUIElementSetMessagingTimeout(app, 0.05f);
            bool copyEnabled = false;
            AXUIElementRef copyItem = hud_ax_find_copy_menu_item(app, &copyEnabled);
            if (copyItem != NULL) {
                if (copyEnabled && AXUIElementPerformAction(copyItem, kAXPressAction) == kAXErrorSuccess) {
                    changed = hud_poll_pasteboard_change(beforeCount, 7);
                }
                CFRelease(copyItem);
            }
            CFRelease(app);
        }

        // Tier 2: Direct background Cmd+C posted to target_pid (no focus steal).
        if (!changed) {
            hud_post_synthetic_cmd_c(target_pid, true);
            changed = hud_poll_pasteboard_change(beforeCount, 8);
        }

        // Tier 3: If target_pid ignored background events while unfocused (e.g. Electron after clicking
        // the Explain pill), briefly activate target_pid (our floating panel stays on top) and send Cmd+C.
        if (!changed) {
            NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
            if (!front || (int32_t)front.processIdentifier != target_pid) {
                if (hud_macos_activate_target_pid(target_pid, 35000)) {
                    hud_post_synthetic_cmd_c(target_pid, false);
                    changed = hud_poll_pasteboard_change(beforeCount, 8);
                }
            }
        }

        if (!changed) {
            return NULL;
        }

        __block NSString *copiedText = nil;
        dispatch_block_t readAndRestoreBlock = ^{
            NSPasteboard *pb = [NSPasteboard generalPasteboard];
            copiedText = [[pb stringForType:NSPasteboardTypeString] copy];

            [pb clearContents];
            if (savedItems.count > 0) {
                NSMutableArray<NSPasteboardItem *> *restored = [NSMutableArray arrayWithCapacity:savedItems.count];
                for (NSDictionary<NSPasteboardType, NSData *> *dict in savedItems) {
                    NSPasteboardItem *item = [[NSPasteboardItem alloc] init];
                    for (NSPasteboardType type in dict) {
                        [item setData:dict[type] forType:type];
                    }
                    [restored addObject:item];
                }
                [pb writeObjects:restored];
            }
            NSData *empty = [NSData data];
            [pb setData:empty forType:@"org.nspasteboard.TransientType"];
            [pb setData:empty forType:@"org.nspasteboard.AutoGeneratedType"];
        };
        if ([NSThread isMainThread]) {
            readAndRestoreBlock();
        } else {
            dispatch_sync(dispatch_get_main_queue(), readAndRestoreBlock);
        }

        if (copiedText == nil) {
            return NULL;
        }
        NSString *trimmed = [copiedText stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if (trimmed.length < 2) {
            return NULL;
        }
        const char *utf8 = [trimmed UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

// --- Native macOS System / Call Audio Capture ---
// Uses CoreAudio Process Tap (`AudioHardwareCreateProcessTap`, macOS 14.2+) by default so Record
// mode captures system audio with ZERO ScreenCaptureKit stream (no purple screen-recording pill
// in the menu bar, no dummy video frames, no monthly Screen Recording re-prompts).
// Automatically falls back to ScreenCaptureKit (`SCStream`) on macOS 13.0–14.1 or if tap setup fails.

typedef void (*hud_audio_pcm_cb)(
    const float *samples,
    size_t count,
    uint32_t sample_rate,
    uint16_t channels,
    void *ctx
);

typedef struct {
    AudioObjectID tapID;
    AudioObjectID aggDevID;
    AudioDeviceIOProcID ioProcID;
    _Atomic uint32_t sampleRate;
    uint16_t channels;
    bool isFloat;
    bool isSignedInt;
    UInt32 bitsPerChannel;
    hud_audio_pcm_cb callback;
    void *userCtx;
} HUDCoreAudioTapState;

API_AVAILABLE(macos(13.0))
@interface HUDSystemAudioDelegate : NSObject <SCStreamOutput, SCStreamDelegate>
@property (nonatomic, assign) hud_audio_pcm_cb callback;
@property (nonatomic, assign) void *userCtx;
@end

static NSLock *g_sys_audio_lock = nil;
static id g_sys_audio_stream = nil;
static id g_sys_audio_delegate = nil;
static HUDCoreAudioTapState *g_sys_audio_tap = NULL;
static AudioObjectPropertyListenerBlock g_sys_audio_tap_alive_listener = nil;
static AudioObjectPropertyListenerBlock g_sys_audio_tap_rate_listener = nil;
static NSString *g_sys_audio_last_error = nil;
static dispatch_queue_t g_sys_audio_queue = nil;
static _Atomic bool g_sys_audio_running = false;
static _Atomic bool g_sys_audio_using_tap = false;

static void hud_sys_audio_init_sync(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        g_sys_audio_lock = [[NSLock alloc] init];
        g_sys_audio_queue = dispatch_queue_create("com.computerhud.system-audio", DISPATCH_QUEUE_SERIAL);
    });
}

@implementation HUDSystemAudioDelegate

- (void)stream:(SCStream *)stream
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
        ofType:(SCStreamOutputType)type API_AVAILABLE(macos(13.0)) {
    (void)stream;
    if (type != SCStreamOutputTypeAudio || !sampleBuffer) {
        return;
    }
    if (!CMSampleBufferIsValid(sampleBuffer) || !CMSampleBufferDataIsReady(sampleBuffer)) {
        return;
    }

    hud_sys_audio_init_sync();
    // Quick unlocked check before allocating buffers; re-verified under lock before invoking callback.
    if (!atomic_load(&g_sys_audio_running)) {
        return;
    }

    CMFormatDescriptionRef fmtDesc = CMSampleBufferGetFormatDescription(sampleBuffer);
    if (!fmtDesc) {
        return;
    }
    const AudioStreamBasicDescription *asbd = CMAudioFormatDescriptionGetStreamBasicDescription(fmtDesc);
    if (!asbd || asbd->mSampleRate <= 0) {
        return;
    }

    uint32_t sampleRate = (uint32_t)asbd->mSampleRate;
    uint16_t channels = (uint16_t)(asbd->mChannelsPerFrame > 0 ? asbd->mChannelsPerFrame : 1);
    bool isFloat = (asbd->mFormatFlags & kAudioFormatFlagIsFloat) != 0;
    bool isSignedInt = (asbd->mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0;
    bool isNonInterleaved = (asbd->mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;
    UInt32 bitsPerChannel = asbd->mBitsPerChannel;

    size_t ablSize = 0;
    OSStatus szStatus = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sampleBuffer,
        &ablSize,
        NULL,
        0,
        NULL,
        NULL,
        0,
        NULL
    );
    if (szStatus != noErr || ablSize == 0) {
        return;
    }

    // Use stack storage for typical 1-8 channel AudioBufferLists & <=4096-frame callbacks
    // so the real-time ScreenCaptureKit audio queue avoids malloc/calloc/free 100-200x/sec.
    uint8_t ablStack[256] __attribute__((aligned(16)));
    AudioBufferList *abl = (ablSize <= sizeof(ablStack))
        ? (AudioBufferList *)ablStack
        : (AudioBufferList *)malloc(ablSize);
    bool ablHeap = (ablSize > sizeof(ablStack));
    if (!abl) {
        return;
    }

    CMBlockBufferRef blockBuffer = NULL;
    OSStatus status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
        sampleBuffer,
        NULL,
        abl,
        ablSize,
        NULL,
        NULL,
        kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
        &blockBuffer
    );

    if (status == noErr && abl->mNumberBuffers > 0) {
        float scratchStack[4096];
        if (isFloat && bitsPerChannel == 32) {
            if (isNonInterleaved && abl->mNumberBuffers > 1) {
                size_t frames = abl->mBuffers[0].mDataByteSize / sizeof(float);
                if (frames > 0 && frames <= 65536) {
                    bool monoHeap = (frames > 4096);
                    float *mono = monoHeap
                        ? (float *)calloc(frames, sizeof(float))
                        : (memset(scratchStack, 0, frames * sizeof(float)), scratchStack);
                    if (mono) {
                        UInt32 bufs = abl->mNumberBuffers;
                        for (UInt32 b = 0; b < bufs; b++) {
                            const float *chData = (const float *)abl->mBuffers[b].mData;
                            if (!chData) continue;
                            size_t n = MIN(frames, abl->mBuffers[b].mDataByteSize / sizeof(float));
                            for (size_t i = 0; i < n; i++) {
                                mono[i] += chData[i];
                            }
                        }
                        float inv = 1.0f / (float)bufs;
                        for (size_t i = 0; i < frames; i++) {
                            mono[i] *= inv;
                        }
                        [g_sys_audio_lock lock];
                        if (self.callback != NULL) {
                            self.callback(mono, frames, sampleRate, 1, self.userCtx);
                        }
                        [g_sys_audio_lock unlock];
                        if (monoHeap) {
                            free(mono);
                        }
                    }
                }
            } else {
                const float *data = (const float *)abl->mBuffers[0].mData;
                size_t count = abl->mBuffers[0].mDataByteSize / sizeof(float);
                if (data && count > 0) {
                    uint16_t effChannels = isNonInterleaved ? 1 : channels;
                    [g_sys_audio_lock lock];
                    if (self.callback != NULL) {
                        self.callback(data, count, sampleRate, effChannels, self.userCtx);
                    }
                    [g_sys_audio_lock unlock];
                }
            }
        } else if (!isFloat && bitsPerChannel == 16) {
            if (isNonInterleaved && abl->mNumberBuffers > 1) {
                size_t frames = abl->mBuffers[0].mDataByteSize / sizeof(int16_t);
                if (frames > 0 && frames <= 65536) {
                    bool monoHeap = (frames > 4096);
                    float *mono = monoHeap
                        ? (float *)calloc(frames, sizeof(float))
                        : (memset(scratchStack, 0, frames * sizeof(float)), scratchStack);
                    if (mono) {
                        UInt32 bufs = abl->mNumberBuffers;
                        for (UInt32 b = 0; b < bufs; b++) {
                            const int16_t *chData = (const int16_t *)abl->mBuffers[b].mData;
                            if (!chData) continue;
                            size_t n = MIN(frames, abl->mBuffers[b].mDataByteSize / sizeof(int16_t));
                            for (size_t i = 0; i < n; i++) {
                                mono[i] += (float)chData[i] / 32768.0f;
                            }
                        }
                        float inv = 1.0f / (float)bufs;
                        for (size_t i = 0; i < frames; i++) {
                            mono[i] *= inv;
                        }
                        [g_sys_audio_lock lock];
                        if (self.callback != NULL) {
                            self.callback(mono, frames, sampleRate, 1, self.userCtx);
                        }
                        [g_sys_audio_lock unlock];
                        if (monoHeap) {
                            free(mono);
                        }
                    }
                }
            } else {
                const int16_t *data = (const int16_t *)abl->mBuffers[0].mData;
                size_t count = abl->mBuffers[0].mDataByteSize / sizeof(int16_t);
                if (data && count > 0 && count <= 131072) {
                    bool convHeap = (count > 4096);
                    float *converted = convHeap
                        ? (float *)malloc(count * sizeof(float))
                        : scratchStack;
                    if (converted) {
                        for (size_t i = 0; i < count; i++) {
                            converted[i] = (float)data[i] / 32768.0f;
                        }
                        uint16_t effChannels = isNonInterleaved ? 1 : channels;
                        [g_sys_audio_lock lock];
                        if (self.callback != NULL) {
                            self.callback(converted, count, sampleRate, effChannels, self.userCtx);
                        }
                        [g_sys_audio_lock unlock];
                        if (convHeap) {
                            free(converted);
                        }
                    }
                }
            }
        } else if (!isFloat && isSignedInt && bitsPerChannel == 32) {
            if (isNonInterleaved && abl->mNumberBuffers > 1) {
                size_t frames = abl->mBuffers[0].mDataByteSize / sizeof(int32_t);
                if (frames > 0 && frames <= 65536) {
                    bool monoHeap = (frames > 4096);
                    float *mono = monoHeap
                        ? (float *)calloc(frames, sizeof(float))
                        : (memset(scratchStack, 0, frames * sizeof(float)), scratchStack);
                    if (mono) {
                        UInt32 bufs = abl->mNumberBuffers;
                        for (UInt32 b = 0; b < bufs; b++) {
                            const int32_t *chData = (const int32_t *)abl->mBuffers[b].mData;
                            if (!chData) continue;
                            size_t n = MIN(frames, abl->mBuffers[b].mDataByteSize / sizeof(int32_t));
                            for (size_t i = 0; i < n; i++) {
                                mono[i] += (float)((double)chData[i] / 2147483648.0);
                            }
                        }
                        float inv = 1.0f / (float)bufs;
                        for (size_t i = 0; i < frames; i++) {
                            mono[i] *= inv;
                        }
                        [g_sys_audio_lock lock];
                        if (self.callback != NULL) {
                            self.callback(mono, frames, sampleRate, 1, self.userCtx);
                        }
                        [g_sys_audio_lock unlock];
                        if (monoHeap) {
                            free(mono);
                        }
                    }
                }
            } else {
                const int32_t *data = (const int32_t *)abl->mBuffers[0].mData;
                size_t count = abl->mBuffers[0].mDataByteSize / sizeof(int32_t);
                if (data && count > 0 && count <= 131072) {
                    bool convHeap = (count > 4096);
                    float *converted = convHeap
                        ? (float *)malloc(count * sizeof(float))
                        : scratchStack;
                    if (converted) {
                        for (size_t i = 0; i < count; i++) {
                            converted[i] = (float)((double)data[i] / 2147483648.0);
                        }
                        uint16_t effChannels = isNonInterleaved ? 1 : channels;
                        [g_sys_audio_lock lock];
                        if (self.callback != NULL) {
                            self.callback(converted, count, sampleRate, effChannels, self.userCtx);
                        }
                        [g_sys_audio_lock unlock];
                        if (convHeap) {
                            free(converted);
                        }
                    }
                }
            }
        } else if (!isFloat && isSignedInt && bitsPerChannel == 24) {
            if (isNonInterleaved && abl->mNumberBuffers > 1) {
                size_t frames = abl->mBuffers[0].mDataByteSize / 3;
                if (frames > 0 && frames <= 65536) {
                    bool monoHeap = (frames > 4096);
                    float *mono = monoHeap
                        ? (float *)calloc(frames, sizeof(float))
                        : (memset(scratchStack, 0, frames * sizeof(float)), scratchStack);
                    if (mono) {
                        UInt32 bufs = abl->mNumberBuffers;
                        for (UInt32 b = 0; b < bufs; b++) {
                            const uint8_t *chData = (const uint8_t *)abl->mBuffers[b].mData;
                            if (!chData) continue;
                            size_t n = MIN(frames, abl->mBuffers[b].mDataByteSize / 3);
                            for (size_t i = 0; i < n; i++) {
                                size_t off = i * 3;
                                int32_t v = (int32_t)chData[off]
                                    | ((int32_t)chData[off + 1] << 8)
                                    | ((int32_t)(int8_t)chData[off + 2] << 16);
                                mono[i] += (float)v / 8388608.0f;
                            }
                        }
                        float inv = 1.0f / (float)bufs;
                        for (size_t i = 0; i < frames; i++) {
                            mono[i] *= inv;
                        }
                        [g_sys_audio_lock lock];
                        if (self.callback != NULL) {
                            self.callback(mono, frames, sampleRate, 1, self.userCtx);
                        }
                        [g_sys_audio_lock unlock];
                        if (monoHeap) {
                            free(mono);
                        }
                    }
                }
            } else {
                const uint8_t *data = (const uint8_t *)abl->mBuffers[0].mData;
                size_t count = abl->mBuffers[0].mDataByteSize / 3;
                if (data && count > 0 && count <= 131072) {
                    bool convHeap = (count > 4096);
                    float *converted = convHeap
                        ? (float *)malloc(count * sizeof(float))
                        : scratchStack;
                    if (converted) {
                        for (size_t i = 0; i < count; i++) {
                            size_t off = i * 3;
                            int32_t v = (int32_t)data[off]
                                | ((int32_t)data[off + 1] << 8)
                                | ((int32_t)(int8_t)data[off + 2] << 16);
                            converted[i] = (float)v / 8388608.0f;
                        }
                        uint16_t effChannels = isNonInterleaved ? 1 : channels;
                        [g_sys_audio_lock lock];
                        if (self.callback != NULL) {
                            self.callback(converted, count, sampleRate, effChannels, self.userCtx);
                        }
                        [g_sys_audio_lock unlock];
                        if (convHeap) {
                            free(converted);
                        }
                    }
                }
            }
        }
    }

    if (blockBuffer) {
        CFRelease(blockBuffer);
    }
    if (ablHeap) {
        free(abl);
    }
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error API_AVAILABLE(macos(13.0)) {
    hud_sys_audio_init_sync();
    [g_sys_audio_lock lock];
    self.callback = NULL;
    self.userCtx = NULL;
    if (error != nil) {
        NSString *desc = error.localizedDescription;
        if (desc.length > 0) {
            g_sys_audio_last_error = [NSString stringWithFormat:@"%@ (code %ld)", desc, (long)error.code];
        } else {
            g_sys_audio_last_error = [NSString stringWithFormat:@"ScreenCaptureKit stream stopped (code %ld)", (long)error.code];
        }
    }
    if (g_sys_audio_stream == stream) {
        g_sys_audio_stream = nil;
        g_sys_audio_delegate = nil;
        atomic_store(&g_sys_audio_running, false);
    }
    [g_sys_audio_lock unlock];
}

@end

bool hud_macos_system_audio_is_running(void) {
    return atomic_load(&g_sys_audio_running);
}

const char *hud_macos_system_audio_backend_name(void) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140200
    if (atomic_load(&g_sys_audio_running)) {
        return atomic_load(&g_sys_audio_using_tap)
            ? "CoreAudio Process Tap (macOS)"
            : "ScreenCaptureKit Audio (macOS)";
    }
    if (@available(macOS 14.2, *)) {
        return "CoreAudio Process Tap (macOS)";
    }
#endif
    return "ScreenCaptureKit Audio (macOS)";
}

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140200
static OSStatus hud_tap_io_proc(
    AudioObjectID inDevice,
    const AudioTimeStamp *inNow,
    const AudioBufferList *inInputData,
    const AudioTimeStamp *inInputTime,
    AudioBufferList *outOutputData,
    const AudioTimeStamp *inOutputTime,
    void *inClientData
) {
    (void)inDevice;
    (void)inNow;
    (void)inInputTime;
    (void)outOutputData;
    (void)inOutputTime;

    if (!inInputData || inInputData->mNumberBuffers == 0 || !inClientData) {
        return noErr;
    }
    if (!atomic_load_explicit(&g_sys_audio_running, memory_order_acquire)) {
        return noErr;
    }

    HUDCoreAudioTapState *st = (HUDCoreAudioTapState *)inClientData;
    if (st->callback == NULL) {
        return noErr;
    }

    uint32_t sampleRate = atomic_load_explicit(&st->sampleRate, memory_order_relaxed);
    if (sampleRate == 0) {
        sampleRate = 48000;
    }

    float scratchStack[4096];
    if (st->isFloat && st->bitsPerChannel == 32) {
        if (inInputData->mNumberBuffers > 1) {
            size_t frames = inInputData->mBuffers[0].mDataByteSize / sizeof(float);
            if (frames > 0 && frames <= 65536) {
                bool monoHeap = (frames > 4096);
                float *mono = monoHeap
                    ? (float *)calloc(frames, sizeof(float))
                    : (memset(scratchStack, 0, frames * sizeof(float)), scratchStack);
                if (mono) {
                    UInt32 bufs = inInputData->mNumberBuffers;
                    for (UInt32 b = 0; b < bufs; b++) {
                        const float *chData = (const float *)inInputData->mBuffers[b].mData;
                        if (!chData) continue;
                        size_t n = MIN(frames, inInputData->mBuffers[b].mDataByteSize / sizeof(float));
                        for (size_t i = 0; i < n; i++) {
                            mono[i] += chData[i];
                        }
                    }
                    float inv = 1.0f / (float)bufs;
                    for (size_t i = 0; i < frames; i++) {
                        mono[i] *= inv;
                    }
                    st->callback(mono, frames, sampleRate, 1, st->userCtx);
                    if (monoHeap) {
                        free(mono);
                    }
                }
            }
        } else {
            const float *data = (const float *)inInputData->mBuffers[0].mData;
            size_t count = inInputData->mBuffers[0].mDataByteSize / sizeof(float);
            if (data && count > 0) {
                uint16_t effCh = (uint16_t)(inInputData->mBuffers[0].mNumberChannels > 0
                    ? inInputData->mBuffers[0].mNumberChannels
                    : st->channels);
                if (effCh == 0) effCh = 1;
                st->callback(data, count, sampleRate, effCh, st->userCtx);
            }
        }
    } else if (!st->isFloat && st->bitsPerChannel == 16) {
        if (inInputData->mNumberBuffers > 1) {
            size_t frames = inInputData->mBuffers[0].mDataByteSize / sizeof(int16_t);
            if (frames > 0 && frames <= 65536) {
                bool monoHeap = (frames > 4096);
                float *mono = monoHeap
                    ? (float *)calloc(frames, sizeof(float))
                    : (memset(scratchStack, 0, frames * sizeof(float)), scratchStack);
                if (mono) {
                    UInt32 bufs = inInputData->mNumberBuffers;
                    for (UInt32 b = 0; b < bufs; b++) {
                        const int16_t *chData = (const int16_t *)inInputData->mBuffers[b].mData;
                        if (!chData) continue;
                        size_t n = MIN(frames, inInputData->mBuffers[b].mDataByteSize / sizeof(int16_t));
                        for (size_t i = 0; i < n; i++) {
                            mono[i] += (float)chData[i] / 32768.0f;
                        }
                    }
                    float inv = 1.0f / (float)bufs;
                    for (size_t i = 0; i < frames; i++) {
                        mono[i] *= inv;
                    }
                    st->callback(mono, frames, sampleRate, 1, st->userCtx);
                    if (monoHeap) {
                        free(mono);
                    }
                }
            }
        } else {
            const int16_t *data = (const int16_t *)inInputData->mBuffers[0].mData;
            size_t count = inInputData->mBuffers[0].mDataByteSize / sizeof(int16_t);
            if (data && count > 0 && count <= 131072) {
                bool convHeap = (count > 4096);
                float *converted = convHeap ? (float *)malloc(count * sizeof(float)) : scratchStack;
                if (converted) {
                    for (size_t i = 0; i < count; i++) {
                        converted[i] = (float)data[i] / 32768.0f;
                    }
                    uint16_t effCh = (uint16_t)(inInputData->mBuffers[0].mNumberChannels > 0
                        ? inInputData->mBuffers[0].mNumberChannels
                        : st->channels);
                    if (effCh == 0) effCh = 1;
                    st->callback(converted, count, sampleRate, effCh, st->userCtx);
                    if (convHeap) {
                        free(converted);
                    }
                }
            }
        }
    } else if (!st->isFloat && st->isSignedInt && st->bitsPerChannel == 32) {
        if (inInputData->mNumberBuffers > 1) {
            size_t frames = inInputData->mBuffers[0].mDataByteSize / sizeof(int32_t);
            if (frames > 0 && frames <= 65536) {
                bool monoHeap = (frames > 4096);
                float *mono = monoHeap
                    ? (float *)calloc(frames, sizeof(float))
                    : (memset(scratchStack, 0, frames * sizeof(float)), scratchStack);
                if (mono) {
                    UInt32 bufs = inInputData->mNumberBuffers;
                    for (UInt32 b = 0; b < bufs; b++) {
                        const int32_t *chData = (const int32_t *)inInputData->mBuffers[b].mData;
                        if (!chData) continue;
                        size_t n = MIN(frames, inInputData->mBuffers[b].mDataByteSize / sizeof(int32_t));
                        for (size_t i = 0; i < n; i++) {
                            mono[i] += (float)((double)chData[i] / 2147483648.0);
                        }
                    }
                    float inv = 1.0f / (float)bufs;
                    for (size_t i = 0; i < frames; i++) {
                        mono[i] *= inv;
                    }
                    st->callback(mono, frames, sampleRate, 1, st->userCtx);
                    if (monoHeap) {
                        free(mono);
                    }
                }
            }
        } else {
            const int32_t *data = (const int32_t *)inInputData->mBuffers[0].mData;
            size_t count = inInputData->mBuffers[0].mDataByteSize / sizeof(int32_t);
            if (data && count > 0 && count <= 131072) {
                bool convHeap = (count > 4096);
                float *converted = convHeap ? (float *)malloc(count * sizeof(float)) : scratchStack;
                if (converted) {
                    for (size_t i = 0; i < count; i++) {
                        converted[i] = (float)((double)data[i] / 2147483648.0);
                    }
                    uint16_t effCh = (uint16_t)(inInputData->mBuffers[0].mNumberChannels > 0
                        ? inInputData->mBuffers[0].mNumberChannels
                        : st->channels);
                    if (effCh == 0) effCh = 1;
                    st->callback(converted, count, sampleRate, effCh, st->userCtx);
                    if (convHeap) {
                        free(converted);
                    }
                }
            }
        }
    }

    return noErr;
}

static void hud_macos_tap_destroy(
    HUDCoreAudioTapState *tap,
    AudioObjectPropertyListenerBlock aliveBlock,
    AudioObjectPropertyListenerBlock rateBlock
) API_AVAILABLE(macos(14.2)) {
    if (!tap) {
        return;
    }
    if (tap->aggDevID != kAudioObjectUnknown) {
        if (aliveBlock != nil) {
            AudioObjectPropertyAddress aliveAddr = {
                kAudioDevicePropertyDeviceIsAlive,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMain
            };
            AudioObjectRemovePropertyListenerBlock(tap->aggDevID, &aliveAddr, g_sys_audio_queue, aliveBlock);
        }
        if (rateBlock != nil) {
            AudioObjectPropertyAddress rateAddr = {
                kAudioDevicePropertyNominalSampleRate,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMain
            };
            AudioObjectRemovePropertyListenerBlock(tap->aggDevID, &rateAddr, g_sys_audio_queue, rateBlock);
        }
        if (tap->ioProcID != NULL) {
            // AudioDeviceStop blocks until any in-flight IOProc finishes, making subsequent free safe.
            AudioDeviceStop(tap->aggDevID, tap->ioProcID);
            AudioDeviceDestroyIOProcID(tap->aggDevID, tap->ioProcID);
            tap->ioProcID = NULL;
        }
        AudioHardwareDestroyAggregateDevice(tap->aggDevID);
        tap->aggDevID = kAudioObjectUnknown;
    }
    if (tap->tapID != kAudioObjectUnknown) {
        AudioHardwareDestroyProcessTap(tap->tapID);
        tap->tapID = kAudioObjectUnknown;
    }
    free(tap);
}

static BOOL hud_macos_tap_audio_start(
    hud_audio_pcm_cb cb,
    void *ctx,
    NSString **outError
) API_AVAILABLE(macos(14.2)) {
    // 1. Exclude our own process from the global audio tap so Computer HUD never captures itself.
    NSMutableArray<NSNumber *> *excludedProcesses = [NSMutableArray array];
    pid_t selfPid = getpid();
    AudioObjectID selfProcessObj = kAudioObjectUnknown;
    AudioObjectPropertyAddress pidAddr = {
        kAudioHardwarePropertyTranslatePIDToProcessObject,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    UInt32 outSize = sizeof(AudioObjectID);
    OSStatus pidErr = AudioObjectGetPropertyData(
        kAudioObjectSystemObject,
        &pidAddr,
        sizeof(pid_t),
        &selfPid,
        &outSize,
        &selfProcessObj
    );
    if (pidErr == noErr && selfProcessObj != kAudioObjectUnknown) {
        [excludedProcesses addObject:@(selfProcessObj)];
    }

    // 2. Create a private, unmuted stereo global process tap (macOS 14.2+).
    CATapDescription *tapDesc = [[CATapDescription alloc] initStereoGlobalTapButExcludeProcesses:excludedProcesses];
    if (!tapDesc) {
        if (outError) *outError = @"Failed to create CATapDescription";
        return NO;
    }
    NSUUID *tapUUID = [NSUUID UUID];
    tapDesc.name = @"Computer HUD System Audio";
    tapDesc.UUID = tapUUID;
    tapDesc.privateTap = YES;
    tapDesc.muteBehavior = CATapUnmuted;

    AudioObjectID tapID = kAudioObjectUnknown;
    OSStatus tapStatus = AudioHardwareCreateProcessTap(tapDesc, &tapID);
    if (tapStatus != noErr || tapID == kAudioObjectUnknown) {
        if (outError) {
            *outError = [NSString stringWithFormat:@"AudioHardwareCreateProcessTap failed (OSStatus %d)", (int)tapStatus];
        }
        return NO;
    }

    // 3. Query tap UID and native audio stream format.
    NSString *tapUID = tapUUID.UUIDString;
    CFStringRef cfTapUID = NULL;
    UInt32 uidSize = sizeof(CFStringRef);
    AudioObjectPropertyAddress uidAddr = {
        kAudioTapPropertyUID,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    if (AudioObjectGetPropertyData(tapID, &uidAddr, 0, NULL, &uidSize, &cfTapUID) == noErr && cfTapUID != NULL) {
        tapUID = (__bridge_transfer NSString *)cfTapUID;
    }

    AudioStreamBasicDescription tapAsbd;
    memset(&tapAsbd, 0, sizeof(tapAsbd));
    UInt32 fmtSize = sizeof(AudioStreamBasicDescription);
    AudioObjectPropertyAddress fmtAddr = {
        kAudioTapPropertyFormat,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    AudioObjectGetPropertyData(tapID, &fmtAddr, 0, NULL, &fmtSize, &tapAsbd);

    // 4. Create a private tap-only aggregate device with a fresh UID per session so async teardown
    //    from a prior session never collides and Bluetooth headsets never drop out of A2DP mode.
    NSString *aggUID = [NSString stringWithFormat:@"com.computerhud.tap.%@", [NSUUID UUID].UUIDString];
    NSDictionary *aggDesc = @{
        @kAudioAggregateDeviceNameKey: @"Computer HUD System Audio Tap",
        @kAudioAggregateDeviceUIDKey: aggUID,
        @kAudioAggregateDeviceIsPrivateKey: @YES,
        @kAudioAggregateDeviceIsStackedKey: @NO,
        @kAudioAggregateDeviceSubDeviceListKey: @[],
        @kAudioAggregateDeviceTapListKey: @[
            @{
                @kAudioSubTapUIDKey: tapUID,
                @kAudioSubTapDriftCompensationKey: @YES,
            }
        ],
    };

    AudioObjectID aggDevID = kAudioObjectUnknown;
    OSStatus aggStatus = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)aggDesc, &aggDevID);
    if (aggStatus != noErr || aggDevID == kAudioObjectUnknown) {
        AudioHardwareDestroyProcessTap(tapID);
        if (outError) {
            *outError = [NSString stringWithFormat:@"AudioHardwareCreateAggregateDevice failed (OSStatus %d)", (int)aggStatus];
        }
        return NO;
    }

    // Fallback: query stream format from the aggregate device input scope if tap format was unset.
    if (tapAsbd.mSampleRate <= 0.0 || tapAsbd.mBitsPerChannel == 0) {
        AudioStreamBasicDescription devAsbd;
        memset(&devAsbd, 0, sizeof(devAsbd));
        UInt32 devFmtSize = sizeof(AudioStreamBasicDescription);
        AudioObjectPropertyAddress devFmtAddr = {
            kAudioDevicePropertyStreamFormat,
            kAudioObjectPropertyScopeInput,
            kAudioObjectPropertyElementMain
        };
        if (AudioObjectGetPropertyData(aggDevID, &devFmtAddr, 0, NULL, &devFmtSize, &devAsbd) == noErr
            && devAsbd.mSampleRate > 0.0) {
            tapAsbd = devAsbd;
        }
    }

    HUDCoreAudioTapState *tapState = (HUDCoreAudioTapState *)calloc(1, sizeof(HUDCoreAudioTapState));
    if (!tapState) {
        AudioHardwareDestroyAggregateDevice(aggDevID);
        AudioHardwareDestroyProcessTap(tapID);
        if (outError) *outError = @"Out of memory allocating CoreAudio tap state";
        return NO;
    }
    tapState->tapID = tapID;
    tapState->aggDevID = aggDevID;
    tapState->ioProcID = NULL;
    uint32_t sampleRate = (tapAsbd.mSampleRate > 0.0) ? (uint32_t)llround(tapAsbd.mSampleRate) : 48000;
    atomic_store(&tapState->sampleRate, sampleRate);
    tapState->channels = (uint16_t)(tapAsbd.mChannelsPerFrame > 0 ? tapAsbd.mChannelsPerFrame : 2);
    if (tapAsbd.mBitsPerChannel > 0) {
        tapState->isFloat = (tapAsbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0;
        tapState->isSignedInt = (tapAsbd.mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0;
        tapState->bitsPerChannel = tapAsbd.mBitsPerChannel;
    } else {
        tapState->isFloat = true;
        tapState->isSignedInt = false;
        tapState->bitsPerChannel = 32;
    }
    tapState->callback = cb;
    tapState->userCtx = ctx;

    OSStatus ioProcStatus = AudioDeviceCreateIOProcID(aggDevID, hud_tap_io_proc, tapState, &tapState->ioProcID);
    if (ioProcStatus != noErr || tapState->ioProcID == NULL) {
        hud_macos_tap_destroy(tapState, nil, nil);
        if (outError) {
            *outError = [NSString stringWithFormat:@"AudioDeviceCreateIOProcID failed (OSStatus %d)", (int)ioProcStatus];
        }
        return NO;
    }

    // 5. Listen for device death or sample rate shifts (e.g. AirPods A2DP <-> HFP) so Rust's
    //    StreamRecoveryPolicy can rebuild the tap cleanly at the new rate.
    AudioObjectID monitoredDevID = aggDevID;
    AudioObjectPropertyListenerBlock aliveBlock = ^(UInt32 inNumberAddresses, const AudioObjectPropertyAddress *inAddresses) {
        (void)inNumberAddresses;
        (void)inAddresses;
        UInt32 isAlive = 1;
        UInt32 sz = sizeof(isAlive);
        AudioObjectPropertyAddress addr = {
            kAudioDevicePropertyDeviceIsAlive,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        if (AudioObjectGetPropertyData(monitoredDevID, &addr, 0, NULL, &sz, &isAlive) != noErr || isAlive == 0) {
            [g_sys_audio_lock lock];
            if (g_sys_audio_tap != NULL && g_sys_audio_tap->aggDevID == monitoredDevID) {
                g_sys_audio_last_error = @"CoreAudio process tap device disconnected";
                atomic_store(&g_sys_audio_running, false);
            }
            [g_sys_audio_lock unlock];
        }
    };
    AudioObjectPropertyListenerBlock rateBlock = ^(UInt32 inNumberAddresses, const AudioObjectPropertyAddress *inAddresses) {
        (void)inNumberAddresses;
        (void)inAddresses;
        Float64 newRate = 0.0;
        UInt32 sz = sizeof(newRate);
        AudioObjectPropertyAddress addr = {
            kAudioDevicePropertyNominalSampleRate,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        if (AudioObjectGetPropertyData(monitoredDevID, &addr, 0, NULL, &sz, &newRate) == noErr && newRate > 0.0) {
            uint32_t rounded = (uint32_t)llround(newRate);
            [g_sys_audio_lock lock];
            if (g_sys_audio_tap != NULL && g_sys_audio_tap->aggDevID == monitoredDevID) {
                uint32_t prevRate = atomic_load(&g_sys_audio_tap->sampleRate);
                if (rounded != prevRate) {
                    g_sys_audio_last_error = [NSString stringWithFormat:@"Audio sample rate changed (%u -> %u Hz); reconnecting tap", prevRate, rounded];
                    atomic_store(&g_sys_audio_running, false);
                }
            }
            [g_sys_audio_lock unlock];
        }
    };

    AudioObjectPropertyAddress aliveAddr = {
        kAudioDevicePropertyDeviceIsAlive,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    AudioObjectPropertyAddress rateAddr = {
        kAudioDevicePropertyNominalSampleRate,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    AudioObjectAddPropertyListenerBlock(aggDevID, &aliveAddr, g_sys_audio_queue, aliveBlock);
    AudioObjectAddPropertyListenerBlock(aggDevID, &rateAddr, g_sys_audio_queue, rateBlock);

    // Start the IOProc BEFORE publishing tapState globally so a concurrent stop
    // cannot free tapState or destroy aggDevID while AudioDeviceStart is running.
    // Early IOProc callbacks safely no-op until g_sys_audio_running is published true.
    OSStatus startStatus = AudioDeviceStart(aggDevID, tapState->ioProcID);
    if (startStatus != noErr) {
        hud_macos_tap_destroy(tapState, aliveBlock, rateBlock);
        if (outError) {
            *outError = [NSString stringWithFormat:@"AudioDeviceStart failed on process tap (OSStatus %d)", (int)startStatus];
        }
        return NO;
    }

    [g_sys_audio_lock lock];
    if (g_sys_audio_tap != NULL || g_sys_audio_stream != nil) {
        [g_sys_audio_lock unlock];
        hud_macos_tap_destroy(tapState, aliveBlock, rateBlock);
        return YES;
    }
    g_sys_audio_last_error = nil;
    g_sys_audio_tap = tapState;
    g_sys_audio_tap_alive_listener = aliveBlock;
    g_sys_audio_tap_rate_listener = rateBlock;
    atomic_store(&g_sys_audio_using_tap, true);
    atomic_store_explicit(&g_sys_audio_running, true, memory_order_release);
    [g_sys_audio_lock unlock];

    return YES;
}
#endif

char *hud_macos_system_audio_last_error(void) {
    if (@available(macOS 13.0, *)) {
        hud_sys_audio_init_sync();
        @autoreleasepool {
            [g_sys_audio_lock lock];
            NSString *err = g_sys_audio_last_error;
            [g_sys_audio_lock unlock];
            if (err != nil && err.length > 0) {
                return strdup([err UTF8String]);
            }
        }
    }
    return NULL;
}

char *hud_macos_system_audio_start(hud_audio_pcm_cb cb, void *ctx) {
    if (cb == NULL) {
        return strdup("missing audio callback");
    }

    if (@available(macOS 13.0, *)) {
        hud_sys_audio_init_sync();
        @autoreleasepool {
            [g_sys_audio_lock lock];
            BOOL alreadyRunning = (g_sys_audio_stream != nil || g_sys_audio_tap != NULL);
            [g_sys_audio_lock unlock];
            if (alreadyRunning) {
                return NULL; // Already running
            }

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140200
            // Prefer CoreAudio Process Tap on macOS 14.2+ (no ScreenCaptureKit purple pill,
            // no dummy video frames, no monthly Screen Recording re-prompts).
            if (@available(macOS 14.2, *)) {
                NSString *tapErr = nil;
                if (hud_macos_tap_audio_start(cb, ctx, &tapErr)) {
                    return NULL;
                }
                // Log/remember failure only if ScreenCaptureKit fallback also fails.
                (void)tapErr;
            }
#endif

            __block SCDisplay *primaryDisplay = nil;
            __block NSString *errStr = nil;
            dispatch_semaphore_t contentSem = dispatch_semaphore_create(0);

            [SCShareableContent getShareableContentWithCompletionHandler:^(SCShareableContent * _Nullable content, NSError * _Nullable error) {
                if (error != nil || content == nil || content.displays.count == 0) {
                    errStr = error.localizedDescription ?: @"No displays available for ScreenCaptureKit audio";
                } else {
                    primaryDisplay = content.displays.firstObject;
                }
                dispatch_semaphore_signal(contentSem);
            }];

            if (dispatch_semaphore_wait(contentSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(5 * NSEC_PER_SEC))) != 0) {
                return strdup("Timed out querying ScreenCaptureKit displays");
            }
            if (errStr != nil || primaryDisplay == nil) {
                return strdup([errStr ?: @"ScreenCaptureKit audio unavailable" UTF8String]);
            }

            SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:primaryDisplay excludingWindows:@[]];
            SCStreamConfiguration *config = [[SCStreamConfiguration alloc] init];
            config.capturesAudio = YES;
            config.excludesCurrentProcessAudio = YES;
            // Use ScreenCaptureKit's native 48kHz stereo format (Rust resamples cleanly to 16kHz mono).
            config.sampleRate = 48000;
            config.channelCount = 2;
            // Small valid video footprint (some macOS builds stall audio if screen output isn't attached).
            config.width = 64;
            config.height = 64;
            config.minimumFrameInterval = CMTimeMake(5, 1);
            config.queueDepth = 2;

            HUDSystemAudioDelegate *delegate = [[HUDSystemAudioDelegate alloc] init];
            delegate.callback = cb;
            delegate.userCtx = ctx;

            SCStream *stream = [[SCStream alloc] initWithFilter:filter configuration:config delegate:delegate];
            if (!stream) {
                return strdup("Failed to initialize ScreenCaptureKit audio stream");
            }

            NSError *screenErr = nil;
            [stream addStreamOutput:delegate type:SCStreamOutputTypeScreen sampleHandlerQueue:g_sys_audio_queue error:&screenErr];

            NSError *addErr = nil;
            BOOL added = [stream addStreamOutput:delegate type:SCStreamOutputTypeAudio sampleHandlerQueue:g_sys_audio_queue error:&addErr];
            if (!added || addErr != nil) {
                return strdup([(addErr.localizedDescription ?: @"Failed to attach system audio output") UTF8String]);
            }

            // Set running before startCapture so initial audio callbacks aren't dropped while start completes.
            [g_sys_audio_lock lock];
            if (g_sys_audio_stream != nil || g_sys_audio_tap != NULL) {
                [g_sys_audio_lock unlock];
                return NULL;
            }
            g_sys_audio_last_error = nil;
            g_sys_audio_delegate = delegate;
            g_sys_audio_stream = stream;
            atomic_store(&g_sys_audio_using_tap, false);
            atomic_store(&g_sys_audio_running, true);
            [g_sys_audio_lock unlock];

            __block NSString *startErrStr = nil;
            dispatch_semaphore_t startSem = dispatch_semaphore_create(0);
            [stream startCaptureWithCompletionHandler:^(NSError * _Nullable error) {
                if (error != nil) {
                    startErrStr = error.localizedDescription ?: @"Failed to start system audio capture";
                }
                dispatch_semaphore_signal(startSem);
            }];

            if (dispatch_semaphore_wait(startSem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(5 * NSEC_PER_SEC))) != 0) {
                [g_sys_audio_lock lock];
                delegate.callback = NULL;
                delegate.userCtx = NULL;
                if (g_sys_audio_stream == stream) {
                    g_sys_audio_stream = nil;
                    g_sys_audio_delegate = nil;
                    atomic_store(&g_sys_audio_running, false);
                }
                [g_sys_audio_lock unlock];
                [stream stopCaptureWithCompletionHandler:^(NSError * _Nullable ignored) {
                    (void)ignored;
                }];
                return strdup("Timed out starting ScreenCaptureKit system audio");
            }
            if (startErrStr != nil) {
                [g_sys_audio_lock lock];
                delegate.callback = NULL;
                delegate.userCtx = NULL;
                if (g_sys_audio_stream == stream) {
                    g_sys_audio_stream = nil;
                    g_sys_audio_delegate = nil;
                    atomic_store(&g_sys_audio_running, false);
                }
                [g_sys_audio_lock unlock];
                return strdup([startErrStr UTF8String]);
            }

            // Guard against didStopWithError racing during startCapture completion.
            [g_sys_audio_lock lock];
            BOOL stillActive = (g_sys_audio_stream == stream && delegate.callback != NULL);
            [g_sys_audio_lock unlock];
            if (!stillActive) {
                return strdup("ScreenCaptureKit system audio stream stopped immediately after start");
            }
            return NULL;
        }
    }

    return strdup("macOS 13.0+ required for system audio capture");
}

void hud_macos_system_audio_stop(void) {
    atomic_store(&g_sys_audio_running, false);
    atomic_store(&g_sys_audio_using_tap, false);
    if (@available(macOS 13.0, *)) {
        hud_sys_audio_init_sync();
        @autoreleasepool {
            [g_sys_audio_lock lock];
            SCStream *stream = (SCStream *)g_sys_audio_stream;
            HUDSystemAudioDelegate *delegate = (HUDSystemAudioDelegate *)g_sys_audio_delegate;
            HUDCoreAudioTapState *tap = g_sys_audio_tap;
            AudioObjectPropertyListenerBlock aliveBlock = g_sys_audio_tap_alive_listener;
            AudioObjectPropertyListenerBlock rateBlock = g_sys_audio_tap_rate_listener;
            g_sys_audio_stream = nil;
            g_sys_audio_delegate = nil;
            g_sys_audio_tap = NULL;
            g_sys_audio_tap_alive_listener = nil;
            g_sys_audio_tap_rate_listener = nil;
            if (delegate != nil) {
                delegate.callback = NULL;
                delegate.userCtx = NULL;
            }
            [g_sys_audio_lock unlock];

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 140200
            if (@available(macOS 14.2, *)) {
                hud_macos_tap_destroy(tap, aliveBlock, rateBlock);
            }
#else
            (void)tap;
            (void)aliveBlock;
            (void)rateBlock;
#endif

            if (stream != nil) {
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [stream stopCaptureWithCompletionHandler:^(NSError * _Nullable error) {
                    (void)error;
                    dispatch_semaphore_signal(sem);
                }];
                dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2 * NSEC_PER_SEC)));
            }
        }
    }
}

// Fast (<2ms) Accessibility lookup of the UI element under a screen click point `(ax_x, ax_y)`.
// Never inspects our own HUD PID, macOS system overlays, or password/text-entry field values.
char *hud_ax_element_at_position(double ax_x, double ax_y, int32_t self_pid) {
    @autoreleasepool {
        if (!AXIsProcessTrusted() || IsSecureEventInputEnabled()) {
            return NULL;
        }
        AXUIElementRef sysWide = AXUIElementCreateSystemWide();
        if (!sysWide) {
            return NULL;
        }
        AXUIElementSetMessagingTimeout(sysWide, 0.05f);
        AXUIElementRef hit = NULL;
        AXError err = AXUIElementCopyElementAtPosition(sysWide, (float)ax_x, (float)ax_y, &hit);
        CFRelease(sysWide);
        if (err != kAXErrorSuccess || !hit) {
            if (hit) CFRelease(hit);
            return NULL;
        }

        pid_t elemPid = 0;
        if (AXUIElementGetPid(hit, &elemPid) != kAXErrorSuccess || elemPid <= 0 || (int32_t)elemPid == self_pid) {
            CFRelease(hit);
            return NULL;
        }
        NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:elemPid];
        if (app && hud_is_system_overlay_owner(app.localizedName ?: @"")) {
            CFRelease(hit);
            return NULL;
        }

        NSString *bestRole = nil;
        NSString *bestLabel = nil;
        AXUIElementRef cur = hit;
        CFRetain(cur);
        for (int depth = 0; depth < 4 && cur != NULL; depth++) {
            AXUIElementSetMessagingTimeout(cur, 0.04f);
            NSString *role = trimConciseAX(copyAXStringAttr(cur, kAXRoleAttribute));
            NSString *subrole = trimConciseAX(copyAXStringAttr(cur, kAXSubroleAttribute));
            if (hud_ax_is_secure_role_subrole(role, subrole)) {
                CFRelease(cur);
                CFRelease(hit);
                return NULL;
            }
            NSString *title = trimConciseAX(copyAXStringAttr(cur, kAXTitleAttribute));
            NSString *desc = trimConciseAX(copyAXStringAttr(cur, kAXDescriptionAttribute));
            NSString *val = nil;
            if ([role isEqualToString:@"AXStaticText"]) {
                val = trimConciseAX(copyAXStringAttr(cur, kAXValueAttribute));
            }
            NSString *cand = title ?: (desc ?: val);
            if (!bestLabel && cand.length > 0 && cand.length <= 80) {
                bestLabel = cand;
            }
            bool isInteractive =
                [role isEqualToString:@"AXButton"] ||
                [role isEqualToString:@"AXTab"] ||
                [role isEqualToString:@"AXRadioButton"] ||
                [role isEqualToString:@"AXMenuItem"] ||
                [role isEqualToString:@"AXLink"] ||
                [role isEqualToString:@"AXRow"] ||
                [role isEqualToString:@"AXOutlineRow"] ||
                [role isEqualToString:@"AXCell"];
            if (isInteractive) {
                bestRole = role;
                if (cand.length > 0 && cand.length <= 80) {
                    bestLabel = cand;
                }
                if (bestLabel.length > 0) {
                    CFRelease(cur);
                    cur = NULL;
                    break;
                }
            } else if (!bestRole && role.length > 0) {
                bestRole = role;
            }

            CFTypeRef parentVal = NULL;
            if (AXUIElementCopyAttributeValue(cur, kAXParentAttribute, &parentVal) == kAXErrorSuccess && parentVal != NULL) {
                if (CFGetTypeID(parentVal) == AXUIElementGetTypeID()) {
                    AXUIElementRef next = (AXUIElementRef)parentVal;
                    CFRelease(cur);
                    cur = next;
                } else {
                    CFRelease(parentVal);
                    CFRelease(cur);
                    cur = NULL;
                }
            } else {
                CFRelease(cur);
                cur = NULL;
            }
        }
        if (cur != NULL) {
            CFRelease(cur);
            cur = NULL;
        }
        CFRelease(hit);

        NSMutableDictionary *payload = [NSMutableDictionary dictionaryWithDictionary:@{
            @"pid": @((int32_t)elemPid)
        }];
        if (bestRole.length > 0) payload[@"role"] = bestRole;
        if (bestLabel.length > 0) payload[@"label"] = bestLabel;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
        if (!jsonData) return NULL;
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

static BOOL hud_is_word_char(unichar c) {
    if (c < 128) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '\'';
    }
    static NSCharacterSet *alnumSet = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        alnumSet = [NSCharacterSet alphanumericCharacterSet];
    });
    return [alnumSet characterIsMember:c] || c == 0x2019;
}

static BOOL hud_is_inner_token_punct(unichar c) {
    return c == '.' || c == ':' || c == '/';
}

static NSString *hud_extract_word_around_index(NSString *str, NSUInteger rawIdx, NSRange *outRange) {
    if (str == nil || str.length < 2) {
        return nil;
    }
    NSUInteger len = str.length;
    NSUInteger idx = rawIdx < len ? rawIdx : (len - 1);

    if (!hud_is_word_char([str characterAtIndex:idx])) {
        BOOL found = NO;
        for (NSUInteger delta = 1; delta <= 2; delta++) {
            if (idx >= delta && hud_is_word_char([str characterAtIndex:(idx - delta)])) {
                idx = idx - delta;
                found = YES;
                break;
            }
            if (idx + delta < len && hud_is_word_char([str characterAtIndex:(idx + delta)])) {
                idx = idx + delta;
                found = YES;
                break;
            }
        }
        if (!found) {
            return nil;
        }
    }

    NSUInteger start = idx;
    while (start > 0) {
        unichar prev = [str characterAtIndex:(start - 1)];
        if (hud_is_word_char(prev)) {
            start--;
        } else if (hud_is_inner_token_punct(prev) && start >= 2 &&
                   hud_is_word_char([str characterAtIndex:(start - 2)])) {
            start--;
        } else {
            break;
        }
    }

    NSUInteger end = idx + 1;
    while (end < len) {
        unichar next = [str characterAtIndex:end];
        if (hud_is_word_char(next)) {
            end++;
        } else if (hud_is_inner_token_punct(next) && end + 1 < len &&
                   hud_is_word_char([str characterAtIndex:(end + 1)])) {
            end++;
        } else {
            break;
        }
    }

    static NSCharacterSet *edgeTrimSet = nil;
    static dispatch_once_t trimOnce;
    dispatch_once(&trimOnce, ^{
        edgeTrimSet = [NSCharacterSet characterSetWithCharactersInString:@"-'’.:/ "];
    });
    while (start < end && [edgeTrimSet characterIsMember:[str characterAtIndex:start]]) {
        start++;
    }
    while (end > start && [edgeTrimSet characterIsMember:[str characterAtIndex:(end - 1)]]) {
        end--;
    }

    if (end <= start) {
        return nil;
    }
    NSUInteger wordLen = end - start;
    if (wordLen < 2 || wordLen > 160) {
        return nil;
    }
    if (outRange != NULL) {
        *outRange = NSMakeRange(start, wordLen);
    }
    return [str substringWithRange:NSMakeRange(start, wordLen)];
}

static bool hud_ax_copy_bounds_for_range(AXUIElementRef elem, CFRange range, CGRect *outRect) {
    if (!elem || !outRect || range.length <= 0) {
        return false;
    }
    AXValueRef rangeVal = AXValueCreate(kAXValueCFRangeType, &range);
    if (!rangeVal) {
        return false;
    }
    CFTypeRef boundsRef = NULL;
    bool ok = false;
    if (AXUIElementCopyParameterizedAttributeValue(
            elem,
            kAXBoundsForRangeParameterizedAttribute,
            rangeVal,
            &boundsRef) == kAXErrorSuccess && boundsRef != NULL) {
        if (CFGetTypeID(boundsRef) == AXValueGetTypeID()) {
            CGRect rect = CGRectZero;
            if (AXValueGetValue((AXValueRef)boundsRef, kAXValueCGRectType, &rect) &&
                isfinite(rect.origin.x) && isfinite(rect.origin.y) &&
                rect.size.width > 1.0 && rect.size.height > 1.0) {
                *outRect = rect;
                ok = true;
            }
        }
        CFRelease(boundsRef);
    }
    CFRelease(rangeVal);
    return ok;
}

static bool hud_ax_copy_element_frame(AXUIElementRef elem, CGRect *outRect) {
    if (!elem || !outRect) {
        return false;
    }
    CFTypeRef posRef = NULL;
    CFTypeRef sizeRef = NULL;
    bool ok = false;
    if (AXUIElementCopyAttributeValue(elem, kAXPositionAttribute, &posRef) == kAXErrorSuccess && posRef != NULL &&
        AXUIElementCopyAttributeValue(elem, kAXSizeAttribute, &sizeRef) == kAXErrorSuccess && sizeRef != NULL) {
        CGPoint pt = CGPointZero;
        CGSize sz = CGSizeZero;
        if (CFGetTypeID(posRef) == AXValueGetTypeID() && CFGetTypeID(sizeRef) == AXValueGetTypeID() &&
            AXValueGetValue((AXValueRef)posRef, kAXValueCGPointType, &pt) &&
            AXValueGetValue((AXValueRef)sizeRef, kAXValueCGSizeType, &sz) &&
            isfinite(pt.x) && isfinite(pt.y) &&
            sz.width > 1.0 && sz.width < 900.0 &&
            sz.height > 1.0 && sz.height < 240.0) {
            *outRect = CGRectMake(pt.x, pt.y, sz.width, sz.height);
            ok = true;
        }
    }
    if (posRef) CFRelease(posRef);
    if (sizeRef) CFRelease(sizeRef);
    return ok;
}

// Fast (<5ms) Accessibility inspection of the word or UI element directly under `(ax_x, ax_y)`.
// Used on right-click to offer an instant Explain pill even when no text was pre-selected.
// Never inspects Computer HUD's own PID, system overlays, or password fields.
char *hud_ax_text_at_position(double ax_x, double ax_y, int32_t self_pid) {
    @autoreleasepool {
        if (!AXIsProcessTrusted()) {
            return NULL;
        }
        AXUIElementRef sysWide = AXUIElementCreateSystemWide();
        if (!sysWide) {
            return NULL;
        }
        AXUIElementSetMessagingTimeout(sysWide, 0.06f);
        AXUIElementRef hit = NULL;
        AXError err = AXUIElementCopyElementAtPosition(sysWide, (float)ax_x, (float)ax_y, &hit);
        CFRelease(sysWide);
        if (err != kAXErrorSuccess || !hit) {
            if (hit) CFRelease(hit);
            return NULL;
        }

        pid_t elemPid = 0;
        if (AXUIElementGetPid(hit, &elemPid) != kAXErrorSuccess || elemPid <= 0 || (int32_t)elemPid == self_pid) {
            CFRelease(hit);
            return NULL;
        }
        NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:elemPid];
        if (app && hud_is_system_overlay_owner(app.localizedName ?: @"")) {
            CFRelease(hit);
            return NULL;
        }

        NSString *bestText = nil;
        bool hasBounds = false;
        CGRect bestBounds = CGRectZero;

        CGPoint cgPt = CGPointMake((CGFloat)ax_x, (CGFloat)ax_y);
        AXValueRef pointVal = AXValueCreate(kAXValueCGPointType, &cgPt);

        AXUIElementRef cur = hit;
        CFRetain(cur);
        for (int depth = 0; depth < 3 && cur != NULL && bestText == nil; depth++) {
            AXUIElementSetMessagingTimeout(cur, 0.05f);
            NSString *role = trimConciseAX(copyAXStringAttr(cur, kAXRoleAttribute));
            NSString *subrole = trimConciseAX(copyAXStringAttr(cur, kAXSubroleAttribute));
            if (IsSecureEventInputEnabled() || hud_ax_is_secure_role_subrole(role, subrole)) {
                CFRelease(cur);
                cur = NULL;
                if (pointVal) CFRelease(pointVal);
                CFRelease(hit);
                return NULL;
            }

            // 1. Check selected text on the hit element directly (some apps auto-select on right-click).
            NSString *selected = copyAXStringAttr(cur, kAXSelectedTextAttribute);
            if (selected != nil) {
                NSString *trimmedSel = [selected stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                if (trimmedSel.length >= 2 && trimmedSel.length <= 420) {
                    bestText = trimmedSel;
                    CFTypeRef selRangeRef = NULL;
                    if (AXUIElementCopyAttributeValue(cur, kAXSelectedTextRangeAttribute, &selRangeRef) == kAXErrorSuccess && selRangeRef != NULL) {
                        if (CFGetTypeID(selRangeRef) == AXValueGetTypeID()) {
                            CFRange sr = CFRangeMake(0, 0);
                            if (AXValueGetValue((AXValueRef)selRangeRef, kAXValueCFRangeType, &sr)) {
                                hasBounds = hud_ax_copy_bounds_for_range(cur, sr, &bestBounds);
                            }
                        }
                        CFRelease(selRangeRef);
                    }
                    break;
                }
            }

            // 2. Parameterized AX text hit-test: resolve the exact word under the cursor.
            if (pointVal != NULL) {
                CFTypeRef rangeRef = NULL;
                if (AXUIElementCopyParameterizedAttributeValue(
                        cur,
                        kAXRangeForPositionParameterizedAttribute,
                        pointVal,
                        &rangeRef) == kAXErrorSuccess && rangeRef != NULL) {
                    CFRange charRange = CFRangeMake(0, 0);
                    bool gotRange = (CFGetTypeID(rangeRef) == AXValueGetTypeID()) &&
                                    AXValueGetValue((AXValueRef)rangeRef, kAXValueCFRangeType, &charRange);
                    CFRelease(rangeRef);

                    if (gotRange && charRange.location >= 0) {
                        NSString *fullVal = copyAXStringAttr(cur, kAXValueAttribute);
                        if (fullVal != nil && fullVal.length >= 2 && (NSUInteger)charRange.location < fullVal.length) {
                            NSRange wordRange = NSMakeRange(0, 0);
                            NSString *word = hud_extract_word_around_index(fullVal, (NSUInteger)charRange.location, &wordRange);
                            if (word != nil) {
                                bestText = word;
                                CFRange cfWordRange = CFRangeMake((CFIndex)wordRange.location, (CFIndex)wordRange.length);
                                hasBounds = hud_ax_copy_bounds_for_range(cur, cfWordRange, &bestBounds);
                                break;
                            }
                        } else {
                            // Huge/virtual text areas (e.g. AXWebArea) may omit kAXValueAttribute;
                            // read a narrow window around charRange.location via kAXStringForRange.
                            CFIndex winStart = charRange.location > 40 ? (charRange.location - 40) : 0;
                            CFRange winRange = CFRangeMake(winStart, 96);
                            AXValueRef winRangeVal = AXValueCreate(kAXValueCFRangeType, &winRange);
                            if (winRangeVal != NULL) {
                                CFTypeRef snippetRef = NULL;
                                if (AXUIElementCopyParameterizedAttributeValue(
                                        cur,
                                        kAXStringForRangeParameterizedAttribute,
                                        winRangeVal,
                                        &snippetRef) == kAXErrorSuccess && snippetRef != NULL) {
                                    if (CFGetTypeID(snippetRef) == CFStringGetTypeID()) {
                                        NSString *snippet = (__bridge NSString *)snippetRef;
                                        NSUInteger localIdx = (NSUInteger)(charRange.location - winStart);
                                        NSRange localWordRange = NSMakeRange(0, 0);
                                        NSString *word = hud_extract_word_around_index(snippet, localIdx, &localWordRange);
                                        if (word != nil) {
                                            bestText = word;
                                            CFRange cfWordRange = CFRangeMake(
                                                winStart + (CFIndex)localWordRange.location,
                                                (CFIndex)localWordRange.length
                                            );
                                            hasBounds = hud_ax_copy_bounds_for_range(cur, cfWordRange, &bestBounds);
                                        }
                                    }
                                    CFRelease(snippetRef);
                                }
                                CFRelease(winRangeVal);
                            }
                            if (bestText != nil) {
                                break;
                            }
                        }
                    }
                }
            }

            // 3. Fallback: concise readable label/text of the clicked link, heading, button, or static text.
            bool isTextOrSemantic =
                [role isEqualToString:@"AXStaticText"] ||
                [role isEqualToString:@"AXHeading"] ||
                [role isEqualToString:@"AXLink"] ||
                [role isEqualToString:@"AXButton"] ||
                [role isEqualToString:@"AXTab"] ||
                [role isEqualToString:@"AXMenuItem"] ||
                [role isEqualToString:@"AXCell"] ||
                [role isEqualToString:@"AXRadioButton"];
            if (isTextOrSemantic) {
                NSString *title = trimConciseAX(copyAXStringAttr(cur, kAXTitleAttribute));
                NSString *val = ([role isEqualToString:@"AXStaticText"] || [role isEqualToString:@"AXHeading"] || [role isEqualToString:@"AXLink"])
                    ? trimConciseAX(copyAXStringAttr(cur, kAXValueAttribute))
                    : nil;
                NSString *desc = trimConciseAX(copyAXStringAttr(cur, kAXDescriptionAttribute));
                NSString *cand = (val.length >= 2 ? val : nil)
                    ?: (title.length >= 2 ? title : nil)
                    ?: (desc.length >= 2 ? desc : nil);
                if (cand != nil && cand.length >= 2 && cand.length <= 220) {
                    bestText = cand;
                    hasBounds = hud_ax_copy_element_frame(cur, &bestBounds);
                    break;
                }
            }

            CFTypeRef parentVal = NULL;
            if (AXUIElementCopyAttributeValue(cur, kAXParentAttribute, &parentVal) == kAXErrorSuccess && parentVal != NULL) {
                if (CFGetTypeID(parentVal) == AXUIElementGetTypeID()) {
                    AXUIElementRef next = (AXUIElementRef)parentVal;
                    CFRelease(cur);
                    cur = next;
                } else {
                    CFRelease(parentVal);
                    CFRelease(cur);
                    cur = NULL;
                }
            } else {
                CFRelease(cur);
                cur = NULL;
            }
        }
        NSString *hitAppName = app.localizedName ?: @"";
        NSString *hitBundleId = app.bundleIdentifier ?: @"";
        NSString *hitWindowTitle = @"";
        CFTypeRef hitWinRef = NULL;
        if (AXUIElementCopyAttributeValue(hit, kAXWindowAttribute, &hitWinRef) == kAXErrorSuccess && hitWinRef != NULL) {
            if (CFGetTypeID(hitWinRef) == AXUIElementGetTypeID()) {
                NSString *t = copyAXStringAttr((AXUIElementRef)hitWinRef, kAXTitleAttribute);
                if (t != nil) {
                    hitWindowTitle = t;
                }
            }
            CFRelease(hitWinRef);
        }
        if (cur != NULL) {
            CFRelease(cur);
        }
        if (pointVal != NULL) {
            CFRelease(pointVal);
        }
        CFRelease(hit);

        if (bestText == nil || bestText.length < 2) {
            return NULL;
        }

        NSDictionary *payload = @{
            @"text": bestText,
            @"hasBounds": @(hasBounds),
            @"x": @(hasBounds ? bestBounds.origin.x : ax_x),
            @"y": @(hasBounds ? bestBounds.origin.y : ax_y),
            @"width": @(hasBounds ? bestBounds.size.width : 0.0),
            @"height": @(hasBounds ? bestBounds.size.height : 0.0),
            @"mouseX": @(ax_x),
            @"mouseY": @(ax_y),
            @"hitPid": @((uint32_t)elemPid),
            @"hitAppName": hitAppName,
            @"hitBundleId": hitBundleId,
            @"hitWindowTitle": hitWindowTitle
        };
        NSError *jsonError = nil;
        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&jsonError];
        if (!jsonData || jsonError) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        const char *utf8 = [jsonStr UTF8String];
        return utf8 ? strdup(utf8) : NULL;
    }
}

typedef void (*HudInteractionCb)(uint32_t kind, double x, double y);

static _Atomic bool g_interaction_monitor_started = false;
static id g_workspace_activate_observer = nil;
static id g_mouse_click_monitor = nil;
static id g_mouse_up_monitor = nil;
static id g_right_click_monitor = nil;
static id g_scroll_monitor = nil;
static id g_shortcut_key_monitor = nil;
static bool g_has_last_left_down = false;
static double g_last_left_down_x = 0.0;
static double g_last_left_down_y = 0.0;
static CFAbsoluteTime g_last_left_down_at = 0.0;
static CFAbsoluteTime g_last_scroll_emit_at = 0.0;
static pthread_mutex_t g_sel_gesture_lock = PTHREAD_MUTEX_INITIALIZER;
static bool g_has_sel_gesture = false;
static double g_sel_down_x = 0.0;
static double g_sel_down_y = 0.0;
static double g_sel_up_x = 0.0;
static double g_sel_up_y = 0.0;
static int32_t g_sel_click_count = 0;

bool hud_macos_last_selection_gesture(
    double *out_down_x,
    double *out_down_y,
    double *out_up_x,
    double *out_up_y,
    int32_t *out_click_count
) {
    pthread_mutex_lock(&g_sel_gesture_lock);
    bool has = g_has_sel_gesture;
    if (has) {
        if (out_down_x) *out_down_x = g_sel_down_x;
        if (out_down_y) *out_down_y = g_sel_down_y;
        if (out_up_x) *out_up_x = g_sel_up_x;
        if (out_up_y) *out_up_y = g_sel_up_y;
        if (out_click_count) *out_click_count = g_sel_click_count;
    }
    pthread_mutex_unlock(&g_sel_gesture_lock);
    return has;
}

// Starts lightweight, privacy-safe global interaction wakeups on the main queue:
// - kind 1: NSWorkspace app activation (⌘Tab, Dock, clicking another app)
// - kind 2: Global left mouse click (passes top-left AX coordinates for clicked-element lookup)
// - kind 3: Navigation/shortcut key wakeup (ONLY if Input Monitoring is already granted; never prompts
//           and never reads typed character strings).
// - kind 4: Global left mouse up for a text-selection gesture (drag >= 6px, double/triple click,
//           or Shift+Click; passes top-left AX coordinates for Highlight-to-Ask detection).
// - kind 5: Global right click / Control+Click (passes top-left AX coordinates for Right-Click Explain).
// - kind 8: Global scroll wheel activity (debounced ~150ms, used to dismiss collapsed Explain pills).
void hud_macos_start_interaction_monitor(int32_t self_pid, HudInteractionCb cb) {
    if (cb == NULL) {
        return;
    }
    if (atomic_exchange(&g_interaction_monitor_started, true)) {
        return;
    }

    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            g_workspace_activate_observer = [[[NSWorkspace sharedWorkspace] notificationCenter]
                addObserverForName:NSWorkspaceDidActivateApplicationNotification
                            object:nil
                             queue:nil
                        usingBlock:^(NSNotification *note) {
                            NSRunningApplication *app = note.userInfo[NSWorkspaceApplicationKey];
                            if (app) {
                                int32_t pid = (int32_t)app.processIdentifier;
                                if (pid <= 0 || pid == self_pid || hud_is_system_overlay_owner(app.localizedName ?: @"")) {
                                    return;
                                }
                            }
                            cb(1, 0.0, 0.0);
                        }];

            g_mouse_click_monitor = [NSEvent
                addGlobalMonitorForEventsMatchingMask:NSEventMaskLeftMouseDown
                                              handler:^(NSEvent * _Nonnull event) {
                                                  NSEventModifierFlags flags = event.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
                                                  bool isCtrlClick = (flags & NSEventModifierFlagControl) != 0 &&
                                                                     (flags & (NSEventModifierFlagCommand | NSEventModifierFlagOption | NSEventModifierFlagShift)) == 0;
                                                  NSPoint loc = [NSEvent mouseLocation];
                                                  double primaryH = CGDisplayBounds(CGMainDisplayID()).size.height;
                                                  double axX = (double)loc.x;
                                                  double axY = primaryH - (double)loc.y;
                                                  if (!isCtrlClick) {
                                                      g_has_last_left_down = true;
                                                      g_last_left_down_x = axX;
                                                      g_last_left_down_y = axY;
                                                      g_last_left_down_at = CFAbsoluteTimeGetCurrent();
                                                  }
                                                  cb(isCtrlClick ? 5 : 2, axX, axY);
                                              }];

            g_mouse_up_monitor = [NSEvent
                addGlobalMonitorForEventsMatchingMask:NSEventMaskLeftMouseUp
                                              handler:^(NSEvent * _Nonnull event) {
                                                  NSPoint loc = [NSEvent mouseLocation];
                                                  double primaryH = CGDisplayBounds(CGMainDisplayID()).size.height;
                                                  double axX = (double)loc.x;
                                                  double axY = primaryH - (double)loc.y;
                                                  CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
                                                  bool wasDragged = false;
                                                  double downX = axX;
                                                  double downY = axY;
                                                  if (g_has_last_left_down && (now - g_last_left_down_at) <= 15.0) {
                                                      downX = g_last_left_down_x;
                                                      downY = g_last_left_down_y;
                                                      double dx = axX - downX;
                                                      double dy = axY - downY;
                                                      wasDragged = hypot(dx, dy) >= 6.0;
                                                  }
                                                  g_has_last_left_down = false;
                                                  bool isMultiClick = event.clickCount >= 2;
                                                  NSEventModifierFlags flags = event.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
                                                  bool hasShift = (flags & NSEventModifierFlagShift) != 0;
                                                  if (wasDragged || isMultiClick || hasShift) {
                                                      pthread_mutex_lock(&g_sel_gesture_lock);
                                                      g_has_sel_gesture = true;
                                                      g_sel_down_x = downX;
                                                      g_sel_down_y = downY;
                                                      g_sel_up_x = axX;
                                                      g_sel_up_y = axY;
                                                      g_sel_click_count = (int32_t)event.clickCount;
                                                      pthread_mutex_unlock(&g_sel_gesture_lock);
                                                      cb(4, axX, axY);
                                                  }
                                              }];

            g_right_click_monitor = [NSEvent
                addGlobalMonitorForEventsMatchingMask:NSEventMaskRightMouseDown
                                              handler:^(NSEvent * _Nonnull event) {
                                                  (void)event;
                                                  NSPoint loc = [NSEvent mouseLocation];
                                                  double primaryH = CGDisplayBounds(CGMainDisplayID()).size.height;
                                                  double axX = (double)loc.x;
                                                  double axY = primaryH - (double)loc.y;
                                                  cb(5, axX, axY);
                                              }];

            g_scroll_monitor = [NSEvent
                addGlobalMonitorForEventsMatchingMask:NSEventMaskScrollWheel
                                              handler:^(NSEvent * _Nonnull event) {
                                                  (void)event;
                                                  CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
                                                  if ((now - g_last_scroll_emit_at) < 0.15) {
                                                      return;
                                                  }
                                                  g_last_scroll_emit_at = now;
                                                  NSPoint loc = [NSEvent mouseLocation];
                                                  double primaryH = CGDisplayBounds(CGMainDisplayID()).size.height;
                                                  double axX = (double)loc.x;
                                                  double axY = primaryH - (double)loc.y;
                                                  cb(8, axX, axY);
                                              }];

            // Prompt-free shortcut & dictation-friction wakeup: only attach if Input Monitoring
            // is already granted. Never reads `event.characters` — only inspects keycodes/modifiers
            // and ignores HUD's own synthetic CGEvents stamped with `kHudSyntheticKeyEventTag`.
            if (CGPreflightListenEventAccess()) {
                g_shortcut_key_monitor = [NSEvent
                    addGlobalMonitorForEventsMatchingMask:NSEventMaskKeyDown
                                                  handler:^(NSEvent * _Nonnull event) {
                                                      CGEventRef cgEv = [event CGEvent];
                                                      if (cgEv != NULL &&
                                                          CGEventGetIntegerValueField(cgEv, kCGEventSourceUserData) == kHudSyntheticKeyEventTag) {
                                                          return;
                                                      }
                                                      NSEventModifierFlags flags = event.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
                                                      unsigned short kc = event.keyCode;
                                                      bool hasCmd = (flags & NSEventModifierFlagCommand) != 0;
                                                      bool hasCtrl = (flags & NSEventModifierFlagControl) != 0;
                                                      bool hasOpt = (flags & NSEventModifierFlagOption) != 0;
                                                      bool hasShift = (flags & NSEventModifierFlagShift) != 0;

                                                      // Backspace / Forward Delete (51 / 117): x=2.0 for word/line delete (Opt/Cmd), x=0.0 for char delete.
                                                      if (kc == 51 || kc == 117) {
                                                          double kindTag = (hasOpt || hasCmd) ? 2.0 : 0.0;
                                                          cb(6, kindTag, 0.0);
                                                          return;
                                                      }
                                                      // Cmd+Z (Undo, keycode 6 on US ANSI): x=1.0.
                                                      if (kc == 6 && hasCmd && !hasShift && !hasOpt && !hasCtrl) {
                                                          cb(6, 1.0, 0.0);
                                                          return;
                                                      }
                                                      // Manual Return / Keypad Enter (36 / 76) without Shift (Shift+Enter inserts newline).
                                                      if ((kc == 36 || kc == 76) && !hasShift) {
                                                          cb(7, hasCmd ? 1.0 : 0.0, 0.0);
                                                          return;
                                                      }
                                                      bool hasNavMod = hasCmd || hasCtrl;
                                                      bool isNavKey = (kc == 48 || kc == 36 || kc == 76 || kc == 53); // Tab, Return, Enter, Esc
                                                      if (hasNavMod || isNavKey) {
                                                          cb(3, 0.0, 0.0);
                                                      }
                                                  }];
            }
        }
    });
}

// ============================================================================
// Native macOS CoreML (Apple Neural Engine) Speaker Embedding Runtime
// Runs any cached 16 kHz waveform -> speaker embedding `.mlmodelc` / `.mlpackage`
// directly on Apple Neural Engine / Metal / CPU via CoreML.framework with zero
// third-party ML runtime dependencies.
// ============================================================================
static NSLock *g_coreml_spk_lock = nil;
static NSLock *g_coreml_spk_infer_lock = nil;
static MLModel *g_coreml_spk_model = nil;
static NSString *g_coreml_spk_input_name = nil;
static NSString *g_coreml_spk_output_name = nil;
static NSInteger g_coreml_spk_input_rank = 2; // 3 -> [1, T, B], 2 -> [1, N], 1 -> [N]
static NSInteger g_coreml_spk_fixed_len = 0;  // For rank 3: fixed T frames (e.g. 300/500); for rank 1/2: fixed PCM samples
static NSInteger g_coreml_spk_min_len = 0;    // Ranged input lower bound (0 = unconstrained)
static NSInteger g_coreml_spk_max_len = 0;    // Ranged input upper bound (0 = unconstrained)
static NSInteger g_coreml_spk_feature_bins = 0; // For rank 3: feature bins (e.g. 80)
static MLMultiArrayDataType g_coreml_spk_input_dtype = MLMultiArrayDataTypeFloat32;
static NSInteger g_coreml_spk_output_dim = 0;
static MLMultiArrayDataType g_coreml_spk_output_dtype = MLMultiArrayDataTypeFloat16;
static _Atomic bool g_coreml_spk_loaded = false;

// Reusable zero-allocation inference buffers (guarded by g_coreml_spk_infer_lock).
static MLMultiArray *g_coreml_spk_cached_in = nil;
static MLDictionaryFeatureProvider *g_coreml_spk_cached_provider = nil;
static size_t g_coreml_spk_cached_frames = 0;
static size_t g_coreml_spk_cached_bins = 0;
static MLMultiArray *g_coreml_spk_cached_out = nil;
static MLPredictionOptions *g_coreml_spk_cached_opts = nil;
static float *g_coreml_spk_scratch_fbank = NULL;
static size_t g_coreml_spk_scratch_cap = 0;
static float *g_coreml_spk_scratch_clean = NULL;
static double *g_coreml_spk_scratch_prefix = NULL;
static size_t g_coreml_spk_scratch_pcm_cap = 0;
static float *g_coreml_spk_scratch_rms = NULL;
static size_t *g_coreml_spk_scratch_starts = NULL;
static size_t g_coreml_spk_scratch_frames_cap = 0;

static void hud_vdsp_fbank_init_tables(void);

static void hud_coreml_spk_init_lock(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        g_coreml_spk_lock = [[NSLock alloc] init];
        g_coreml_spk_infer_lock = [[NSLock alloc] init];
    });
}

static void hud_coreml_spk_clear_cache_locked(void) {
    g_coreml_spk_cached_in = nil;
    g_coreml_spk_cached_provider = nil;
    g_coreml_spk_cached_frames = 0;
    g_coreml_spk_cached_bins = 0;
    g_coreml_spk_cached_out = nil;
    g_coreml_spk_cached_opts = nil;
}

void hud_macos_coreml_speaker_input_spec(int32_t *out_rank, int32_t *out_frames, int32_t *out_bins) {
    hud_coreml_spk_init_lock();
    [g_coreml_spk_lock lock];
    if (out_rank) *out_rank = (int32_t)g_coreml_spk_input_rank;
    if (out_frames) *out_frames = (int32_t)g_coreml_spk_fixed_len;
    if (out_bins) *out_bins = (int32_t)g_coreml_spk_feature_bins;
    [g_coreml_spk_lock unlock];
}

static BOOL hud_coreml_mil_has_ane_stall_op(NSURL *compiledUrl) {
    // Unoptimized CAM++ .mlmodelc bundles contain 52 `avg_pool(kernel=100, ceil_mode=true)` ops
    // that trigger a multi-minute ANECompilerService AOT stall. Detect them and route those legacy
    // bundles to CPU+GPU while running ANE-clean bundles on Apple Neural Engine (`MLComputeUnitsAll`).
    NSURL *milUrl = [compiledUrl URLByAppendingPathComponent:@"model.mil"];
    NSData *data = [NSData dataWithContentsOfURL:milUrl options:NSDataReadingMappedIfSafe error:nil];
    if (!data || data.length == 0) {
        return NO;
    }
    const char *needle = "avg_pool(";
    return memmem(data.bytes, data.length, needle, strlen(needle)) != NULL;
}

char *hud_macos_coreml_speaker_load(const char *model_path) {
    if (model_path == NULL || model_path[0] == '\0') {
        return strdup("empty CoreML speaker model path");
    }
    if (@available(macOS 12.0, *)) {
        hud_coreml_spk_init_lock();
        @autoreleasepool {
            NSString *path = [NSString stringWithUTF8String:model_path];
            if (path.length == 0) {
                return strdup("invalid UTF-8 CoreML speaker model path");
            }
            NSURL *url = [NSURL fileURLWithPath:path];
            BOOL isDir = NO;
            if (![[NSFileManager defaultManager] fileExistsAtPath:path isDirectory:&isDir]) {
                return strdup("CoreML speaker model path does not exist");
            }

            NSURL *compiledUrl = url;
            BOOL compiledTemp = NO;
            NSError *err = nil;
            NSString *ext = path.pathExtension.lowercaseString;
            if (![ext isEqualToString:@"mlmodelc"]) {
                err = nil;
                compiledUrl = [MLModel compileModelAtURL:url error:&err];
                if (compiledUrl == nil) {
                    NSString *msg = err.localizedDescription ?: @"failed to compile CoreML speaker model";
                    return strdup([msg UTF8String]);
                }
                compiledTemp = YES;
            }

            MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
            if (hud_coreml_mil_has_ane_stall_op(compiledUrl)) {
                cfg.computeUnits = MLComputeUnitsCPUAndGPU;
            } else {
                // ANE-optimized graph: runs in ~0.6ms on Apple Neural Engine (M-series) with ~60ms cached load.
                cfg.computeUnits = MLComputeUnitsAll;
            }
            err = nil;
            MLModel *model = [MLModel modelWithContentsOfURL:compiledUrl configuration:cfg error:&err];
            if (model == nil && cfg.computeUnits == MLComputeUnitsAll) {
                // Graceful fallback to CPU+GPU if ANE compilation fails on an unusual host.
                cfg.computeUnits = MLComputeUnitsCPUAndGPU;
                err = nil;
                model = [MLModel modelWithContentsOfURL:compiledUrl configuration:cfg error:&err];
            }
            if (compiledTemp && compiledUrl != nil) {
                [[NSFileManager defaultManager] removeItemAtURL:compiledUrl error:nil];
            }
            if (model == nil) {
                NSString *msg = err.localizedDescription ?: @"failed to load CoreML speaker model";
                return strdup([msg UTF8String]);
            }

            // Discover first MLMultiArray input and output features.
            NSString *inputName = nil;
            NSInteger inputRank = 2;
            NSInteger fixedLen = 0;
            NSInteger minLen = 0;
            NSInteger maxLen = 0;
            NSInteger featureBins = 0;
            MLMultiArrayDataType inputDtype = MLMultiArrayDataTypeFloat32;
            NSDictionary<NSString *, MLFeatureDescription *> *inputs = model.modelDescription.inputDescriptionsByName;
            for (NSString *key in inputs) {
                MLFeatureDescription *desc = inputs[key];
                if (desc.type == MLFeatureTypeMultiArray) {
                    inputName = key;
                    MLMultiArrayConstraint *constraint = desc.multiArrayConstraint;
                    if (constraint != nil) {
                        inputDtype = constraint.dataType;
                    }
                    if (constraint != nil && constraint.shape.count > 0) {
                        inputRank = (NSInteger)constraint.shape.count;
                        BOOL hasRange = (constraint.shapeConstraint != nil &&
                            constraint.shapeConstraint.type == MLMultiArrayShapeConstraintTypeRange);
                        if (inputRank == 3) {
                            // Shape [1, T, B] (e.g. CAM++ [1, 300, 80] or [1, 500, 80])
                            NSInteger dimT = constraint.shape[1].integerValue;
                            NSInteger dimB = constraint.shape[2].integerValue;
                            featureBins = dimB > 0 ? dimB : 80;
                            if (!hasRange && dimT > 0) {
                                fixedLen = dimT;
                            } else if (hasRange && constraint.shapeConstraint.sizeRangeForDimension.count >= 2) {
                                NSRange r = constraint.shapeConstraint.sizeRangeForDimension[1].rangeValue;
                                if (r.location > 0) minLen = (NSInteger)r.location;
                                if (r.length > 0 && r.length < (NSUInteger)NSIntegerMax) {
                                    maxLen = (NSInteger)(r.location + r.length - 1);
                                }
                            }
                        } else {
                            NSInteger lastDim = constraint.shape.lastObject.integerValue;
                            if (!hasRange && lastDim > 0) {
                                fixedLen = lastDim;
                            } else if (hasRange && constraint.shapeConstraint.sizeRangeForDimension.count > 0) {
                                NSRange r = constraint.shapeConstraint.sizeRangeForDimension.lastObject.rangeValue;
                                if (r.location > 0) minLen = (NSInteger)r.location;
                                if (r.length > 0 && r.length < (NSUInteger)NSIntegerMax) {
                                    maxLen = (NSInteger)(r.location + r.length - 1);
                                }
                            }
                        }
                    }
                    break;
                }
            }

            NSString *outputName = nil;
            NSInteger outputDim = 0;
            MLMultiArrayDataType outputDtype = MLMultiArrayDataTypeFloat16;
            NSDictionary<NSString *, MLFeatureDescription *> *outputs = model.modelDescription.outputDescriptionsByName;
            for (NSString *key in outputs) {
                MLFeatureDescription *desc = outputs[key];
                if (desc.type == MLFeatureTypeMultiArray) {
                    outputName = key;
                    MLMultiArrayConstraint *oc = desc.multiArrayConstraint;
                    if (oc != nil) {
                        outputDtype = oc.dataType;
                        if (oc.shape.count > 0) {
                            outputDim = oc.shape.lastObject.integerValue;
                        }
                    }
                    break;
                }
            }

            if (inputName == nil || outputName == nil) {
                return strdup("CoreML speaker model missing MLMultiArray input/output");
            }

            [g_coreml_spk_infer_lock lock];
            hud_coreml_spk_clear_cache_locked();
            [g_coreml_spk_lock lock];
            g_coreml_spk_model = model;
            g_coreml_spk_input_name = inputName;
            g_coreml_spk_output_name = outputName;
            g_coreml_spk_input_rank = inputRank;
            g_coreml_spk_fixed_len = fixedLen;
            g_coreml_spk_min_len = minLen;
            g_coreml_spk_max_len = maxLen;
            g_coreml_spk_feature_bins = featureBins;
            g_coreml_spk_input_dtype = inputDtype;
            g_coreml_spk_output_dim = outputDim;
            g_coreml_spk_output_dtype = outputDtype;
            atomic_store(&g_coreml_spk_loaded, true);
            [g_coreml_spk_lock unlock];

            // Pre-allocate reusable input/output MLMultiArrays & vDSP tables at load time so
            // even the very first `embed()` call performs zero CoreML/DSP allocations.
            hud_vdsp_fbank_init_tables();
            if (inputRank == 3 && fixedLen > 0 && featureBins > 0) {
                MLMultiArrayDataType allocType =
                    (inputDtype == MLMultiArrayDataTypeFloat16)
                        ? MLMultiArrayDataTypeFloat16
                        : MLMultiArrayDataTypeFloat32;
                err = nil;
                MLMultiArray *inArr = [[MLMultiArray alloc]
                    initWithShape:@[ @1, @(fixedLen), @(featureBins) ]
                         dataType:allocType
                            error:&err];
                if (inArr != nil) {
                    MLFeatureValue *iv = [MLFeatureValue featureValueWithMultiArray:inArr];
                    err = nil;
                    MLDictionaryFeatureProvider *prov = [[MLDictionaryFeatureProvider alloc]
                        initWithDictionary:@{ inputName: iv }
                                     error:&err];
                    if (prov != nil) {
                        g_coreml_spk_cached_in = inArr;
                        g_coreml_spk_cached_provider = prov;
                        g_coreml_spk_cached_frames = (size_t)fixedLen;
                        g_coreml_spk_cached_bins = (size_t)featureBins;
                    }
                }
            }
            if (outputDim > 0) {
                MLMultiArrayDataType outAlloc =
                    (outputDtype == MLMultiArrayDataTypeFloat16 || outputDtype == MLMultiArrayDataTypeFloat32)
                        ? outputDtype
                        : MLMultiArrayDataTypeFloat32;
                err = nil;
                MLMultiArray *outArr = [[MLMultiArray alloc]
                    initWithShape:@[ @1, @(outputDim) ]
                         dataType:outAlloc
                            error:&err];
                if (outArr != nil) {
                    MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
                    opts.outputBackings = @{ outputName: outArr };
                    g_coreml_spk_cached_out = outArr;
                    g_coreml_spk_cached_opts = opts;
                }
            }
            [g_coreml_spk_infer_lock unlock];
            return NULL;
        }
    }
    return strdup("macOS 12.0+ required for CoreML speaker embeddings");
}

static BOOL hud_coreml_array_is_packed_1d_or_2d(MLMultiArray *arr) {
    NSArray<NSNumber *> *strides = arr.strides;
    if (strides.count == 0) return NO;
    if (strides.lastObject.integerValue != 1) return NO;
    if (strides.count == 2 && arr.shape[0].integerValue == 1) return YES;
    return strides.count == 1;
}

static BOOL hud_coreml_array_is_packed_3d(MLMultiArray *arr, size_t bins) {
    NSArray<NSNumber *> *strides = arr.strides;
    if (strides.count != 3) return NO;
    return strides[2].integerValue == 1 && (size_t)strides[1].integerValue == bins;
}

static int32_t hud_coreml_copy_output_array(MLMultiArray *outArr, float *out_emb, size_t max_out_len) {
    if (outArr == nil || outArr.count <= 0) {
        return -7;
    }
    size_t count = (size_t)outArr.count;
    if (count > max_out_len) {
        count = max_out_len;
    }

    // Fast SIMD path for contiguous 1D / [1, D] Float16/Float32 outputs (avoids 192 NSNumber boxings)
    // using `getBytesWithHandler:` so IOSurface/ANE memory synchronization is guaranteed.
    if (hud_coreml_array_is_packed_1d_or_2d(outArr)) {
        MLMultiArrayDataType dt = outArr.dataType;
        if (dt == MLMultiArrayDataTypeFloat16 || dt == MLMultiArrayDataTypeFloat32) {
            if (@available(macOS 12.3, *)) {
                __block BOOL copied = NO;
                [outArr getBytesWithHandler:^(const void *bytes, NSInteger size) {
                    size_t elemSize = (dt == MLMultiArrayDataTypeFloat16) ? sizeof(uint16_t) : sizeof(float);
                    if (bytes != NULL && (size_t)size >= count * elemSize) {
                        if (dt == MLMultiArrayDataTypeFloat16) {
                            vImage_Buffer srcBuf = { (void *)bytes, 1, count, count * sizeof(uint16_t) };
                            vImage_Buffer dstBuf = { (void *)out_emb, 1, count, count * sizeof(float) };
                            if (vImageConvert_Planar16FtoPlanarF(&srcBuf, &dstBuf, 0) == kvImageNoError) {
                                copied = YES;
                            }
                        } else {
                            memcpy(out_emb, bytes, count * sizeof(float));
                            copied = YES;
                        }
                    }
                }];
                if (copied) {
                    return (int32_t)count;
                }
            }
        }
    }

    // Safe fallback for any strided or unusual dtype.
    for (size_t i = 0; i < count; i++) {
        out_emb[i] = [outArr objectAtIndexedSubscript:(NSInteger)i].floatValue;
    }
    return (int32_t)count;
}

static BOOL hud_coreml_fill_fbank_input(
    MLMultiArray *inputArr,
    const float *fbank,
    size_t frames,
    size_t bins
) {
    size_t total = frames * bins;
    MLMultiArrayDataType dt = inputArr.dataType;
    BOOL packed = hud_coreml_array_is_packed_3d(inputArr, bins);

    if (packed && (dt == MLMultiArrayDataTypeFloat16 || dt == MLMultiArrayDataTypeFloat32)) {
        if (@available(macOS 12.3, *)) {
            __block BOOL ok = NO;
            [inputArr getMutableBytesWithHandler:^(void *mutableBytes, NSInteger size, NSArray<NSNumber *> *strides) {
                (void)strides;
                size_t elemSize = (dt == MLMultiArrayDataTypeFloat16) ? sizeof(uint16_t) : sizeof(float);
                if (mutableBytes != NULL && (size_t)size >= total * elemSize) {
                    if (dt == MLMultiArrayDataTypeFloat16) {
                        vImage_Buffer srcBuf = { (void *)fbank, 1, total, total * sizeof(float) };
                        vImage_Buffer dstBuf = { mutableBytes, 1, total, total * sizeof(uint16_t) };
                        ok = (vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0) == kvImageNoError);
                    } else {
                        memcpy(mutableBytes, fbank, total * sizeof(float));
                        ok = YES;
                    }
                }
            }];
            if (ok) return YES;
        }
        void *ptr = inputArr.dataPointer;
        if (ptr == NULL) return NO;
        if (dt == MLMultiArrayDataTypeFloat16) {
            vImage_Buffer srcBuf = { (void *)fbank, 1, total, total * sizeof(float) };
            vImage_Buffer dstBuf = { ptr, 1, total, total * sizeof(uint16_t) };
            if (vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dstBuf, 0) == kvImageNoError) {
                return YES;
            }
            __fp16 *dst = (__fp16 *)ptr;
            for (size_t i = 0; i < total; i++) dst[i] = (__fp16)fbank[i];
            return YES;
        } else {
            memcpy(ptr, fbank, total * sizeof(float));
            return YES;
        }
    }

    // Strided fallback
    NSInteger s1 = inputArr.strides[1].integerValue;
    NSInteger s2 = inputArr.strides[2].integerValue;
    void *ptr = inputArr.dataPointer;
    if (ptr == NULL) return NO;
    if (dt == MLMultiArrayDataTypeFloat16) {
        __fp16 *dst = (__fp16 *)ptr;
        for (size_t t = 0; t < frames; t++) {
            const float *srcRow = fbank + t * bins;
            __fp16 *dstRow = dst + (NSInteger)t * s1;
            for (size_t b = 0; b < bins; b++) {
                dstRow[(NSInteger)b * s2] = (__fp16)srcRow[b];
            }
        }
    } else {
        float *dst = (float *)ptr;
        for (size_t t = 0; t < frames; t++) {
            const float *srcRow = fbank + t * bins;
            float *dstRow = dst + (NSInteger)t * s1;
            for (size_t b = 0; b < bins; b++) {
                dstRow[(NSInteger)b * s2] = srcRow[b];
            }
        }
    }
    return YES;
}

// Runs CoreML speaker inference on a `[frames, bins]` row-major float32 fbank matrix using
// persistent cached MLMultiArray/provider/outputBackings (zero per-call CoreML allocations).
// Caller MUST hold `g_coreml_spk_infer_lock`.
static int32_t hud_coreml_run_fbank_locked(
    const float *fbank,
    size_t frames,
    size_t bins,
    float *out_emb,
    size_t max_out_len
) {
    [g_coreml_spk_lock lock];
    MLModel *model = g_coreml_spk_model;
    NSString *inputName = g_coreml_spk_input_name;
    NSString *outputName = g_coreml_spk_output_name;
    MLMultiArrayDataType inputDtype = g_coreml_spk_input_dtype;
    NSInteger outputDim = g_coreml_spk_output_dim;
    MLMultiArrayDataType outputDtype = g_coreml_spk_output_dtype;
    [g_coreml_spk_lock unlock];

    if (model == nil || inputName == nil || outputName == nil) {
        return -2;
    }

    NSError *err = nil;
    if (g_coreml_spk_cached_in == nil ||
        g_coreml_spk_cached_frames != frames ||
        g_coreml_spk_cached_bins != bins) {
        NSArray<NSNumber *> *shape = @[ @1, @(frames), @(bins) ];
        MLMultiArrayDataType allocType =
            (inputDtype == MLMultiArrayDataTypeFloat16)
                ? MLMultiArrayDataTypeFloat16
                : MLMultiArrayDataTypeFloat32;
        MLMultiArray *inputArr = [[MLMultiArray alloc] initWithShape:shape
                                                            dataType:allocType
                                                               error:&err];
        if (inputArr == nil) {
            return -3;
        }
        MLFeatureValue *inputVal = [MLFeatureValue featureValueWithMultiArray:inputArr];
        err = nil;
        MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{ inputName: inputVal }
                         error:&err];
        if (provider == nil) {
            return -5;
        }
        g_coreml_spk_cached_in = inputArr;
        g_coreml_spk_cached_provider = provider;
        g_coreml_spk_cached_frames = frames;
        g_coreml_spk_cached_bins = bins;
    }

    if (g_coreml_spk_cached_out == nil && outputDim > 0) {
        MLMultiArrayDataType outAlloc =
            (outputDtype == MLMultiArrayDataTypeFloat16 || outputDtype == MLMultiArrayDataTypeFloat32)
                ? outputDtype
                : MLMultiArrayDataTypeFloat32;
        err = nil;
        MLMultiArray *outArr = [[MLMultiArray alloc] initWithShape:@[ @1, @(outputDim) ]
                                                          dataType:outAlloc
                                                             error:&err];
        if (outArr != nil) {
            MLPredictionOptions *opts = [[MLPredictionOptions alloc] init];
            opts.outputBackings = @{ outputName: outArr };
            g_coreml_spk_cached_out = outArr;
            g_coreml_spk_cached_opts = opts;
        }
    }

    if (!hud_coreml_fill_fbank_input(g_coreml_spk_cached_in, fbank, frames, bins)) {
        return -4;
    }

    err = nil;
    id<MLFeatureProvider> prediction = nil;
    if (g_coreml_spk_cached_opts != nil) {
        prediction = [model predictionFromFeatures:g_coreml_spk_cached_provider
                                           options:g_coreml_spk_cached_opts
                                             error:&err];
        if (prediction == nil) {
            // If outputBacking shape/dtype was rejected by a custom model, clear and retry without backing.
            g_coreml_spk_cached_out = nil;
            g_coreml_spk_cached_opts = nil;
            err = nil;
            prediction = [model predictionFromFeatures:g_coreml_spk_cached_provider error:&err];
        }
    } else {
        prediction = [model predictionFromFeatures:g_coreml_spk_cached_provider error:&err];
    }
    if (prediction == nil) {
        return -6;
    }

    MLMultiArray *outArr = (g_coreml_spk_cached_out != nil)
        ? g_coreml_spk_cached_out
        : [prediction featureValueForName:outputName].multiArrayValue;
    return hud_coreml_copy_output_array(outArr, out_emb, max_out_len);
}

// ============================================================================
// Accelerate vDSP Kaldi 80-bin Log-Mel Fbank + CoreML ANE Fused Entry Point
// Exact numerical parity with `dictation_core::diarization::compute_kaldi_fbank_80`,
// running in ~0.08ms for 300 frames even in Rust debug builds.
// ============================================================================
#define HUD_FBANK_SR 16000.0f
#define HUD_FBANK_FRAME_LEN 400
#define HUD_FBANK_HOP_LEN 160
#define HUD_FBANK_FFT_LOG2 9
#define HUD_FBANK_FFT_SIZE 512
#define HUD_FBANK_HALF_FFT 256
#define HUD_FBANK_FFT_BINS 257
#define HUD_FBANK_MEL_BINS 80

typedef struct {
    int start_bin;
    int len;
    int offset;
} HudMelFilterSpan;

static FFTSetup g_vdsp_fft_setup = NULL;
static float g_vdsp_povey[HUD_FBANK_FRAME_LEN];
static HudMelFilterSpan g_vdsp_mel_spans[HUD_FBANK_MEL_BINS];
static float g_vdsp_mel_weights[HUD_FBANK_FFT_BINS * 4]; // contiguous weight pool (actual ~510 floats)

static void hud_vdsp_fbank_init_tables(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        g_vdsp_fft_setup = vDSP_create_fftsetup(HUD_FBANK_FFT_LOG2, kFFTRadix2);
        const float two_pi = 2.0f * (float)M_PI;
        for (int n = 0; n < HUD_FBANK_FRAME_LEN; n++) {
            float hann = 0.5f - 0.5f * cosf(two_pi * (float)n / (float)(HUD_FBANK_FRAME_LEN - 1));
            g_vdsp_povey[n] = powf(hann > 0.0f ? hann : 0.0f, 0.85f);
        }
        float mel_low = 1127.0f * logf(1.0f + 20.0f / 700.0f);
        float mel_high = 1127.0f * logf(1.0f + (HUD_FBANK_SR * 0.5f) / 700.0f);
        float mel_delta = (mel_high - mel_low) / (float)(HUD_FBANK_MEL_BINS + 1);
        float bin_hz = HUD_FBANK_SR / (float)HUD_FBANK_FFT_SIZE;
        int w_cursor = 0;
        for (int b = 0; b < HUD_FBANK_MEL_BINS; b++) {
            float left_mel = mel_low + (float)b * mel_delta;
            float center_mel = mel_low + (float)(b + 1) * mel_delta;
            float right_mel = mel_low + (float)(b + 2) * mel_delta;
            int start_bin = -1;
            int len = 0;
            int off = w_cursor;
            for (int bin = 0; bin < HUD_FBANK_FFT_BINS; bin++) {
                float m = 1127.0f * logf(1.0f + ((float)bin * bin_hz) / 700.0f);
                float up = (m - left_mel) / (center_mel - left_mel);
                float down = (right_mel - m) / (right_mel - center_mel);
                float w = up < down ? up : down;
                if (w > 0.0f && w_cursor < (int)(sizeof(g_vdsp_mel_weights) / sizeof(float))) {
                    if (start_bin < 0) start_bin = bin;
                    // Pre-multiply by 0.25 to compensate for vDSP_fft_zrip's 2x amplitude scaling
                    // (|2*X|^2 = 4*|X|^2), eliminating a per-frame vDSP_vsmul pass.
                    g_vdsp_mel_weights[w_cursor++] = w * 0.25f;
                    len++;
                }
            }
            g_vdsp_mel_spans[b].start_bin = start_bin >= 0 ? start_bin : 0;
            g_vdsp_mel_spans[b].len = len;
            g_vdsp_mel_spans[b].offset = off;
        }
    });
}

int32_t hud_macos_coreml_speaker_embed_pcm_fbank(
    const float *pcm,
    size_t pcm_len,
    size_t target_frames,
    float *out_emb,
    size_t max_out_len
) {
    if (pcm == NULL || pcm_len < HUD_FBANK_FRAME_LEN + HUD_FBANK_HOP_LEN * 8 ||
        out_emb == NULL || max_out_len == 0) {
        return -1;
    }
    if (@available(macOS 12.0, *)) {
        hud_coreml_spk_init_lock();
        hud_vdsp_fbank_init_tables();
        if (g_vdsp_fft_setup == NULL) {
            return -1;
        }

        size_t max_possible_frames = (pcm_len - HUD_FBANK_FRAME_LEN) / HUD_FBANK_HOP_LEN + 1;
        if (max_possible_frames < 55) {
            return -10;
        }

        @autoreleasepool {
            [g_coreml_spk_infer_lock lock];

            // Ensure persistent heap scratch buffers (zero per-call allocs, <8 KB stack usage so
            // 512 KB macOS worker/tokio threads can never stack-overflow).
            if (g_coreml_spk_scratch_pcm_cap < pcm_len) {
                float *nc = (float *)realloc(g_coreml_spk_scratch_clean, pcm_len * sizeof(float));
                if (nc == NULL) {
                    [g_coreml_spk_infer_lock unlock];
                    return -11;
                }
                g_coreml_spk_scratch_clean = nc;
                double *np = (double *)realloc(g_coreml_spk_scratch_prefix, (pcm_len + 1) * sizeof(double));
                if (np == NULL) {
                    [g_coreml_spk_infer_lock unlock];
                    return -11;
                }
                g_coreml_spk_scratch_prefix = np;
                g_coreml_spk_scratch_pcm_cap = pcm_len;
            }
            if (g_coreml_spk_scratch_frames_cap < max_possible_frames) {
                float *nr = (float *)realloc(g_coreml_spk_scratch_rms, max_possible_frames * sizeof(float));
                if (nr == NULL) {
                    [g_coreml_spk_infer_lock unlock];
                    return -11;
                }
                g_coreml_spk_scratch_rms = nr;
                size_t *ns = (size_t *)realloc(g_coreml_spk_scratch_starts, max_possible_frames * sizeof(size_t));
                if (ns == NULL) {
                    [g_coreml_spk_infer_lock unlock];
                    return -11;
                }
                g_coreml_spk_scratch_starts = ns;
                g_coreml_spk_scratch_frames_cap = max_possible_frames;
            }

            float *clean_pcm = g_coreml_spk_scratch_clean;
            double *sq_prefix = g_coreml_spk_scratch_prefix;
            float *frame_rms = g_coreml_spk_scratch_rms;
            size_t *active_starts = g_coreml_spk_scratch_starts;

            double acc_sq = 0.0;
            sq_prefix[0] = 0.0;
            for (size_t i = 0; i < pcm_len; i++) {
                float v = pcm[i];
                if (!isfinite(v)) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                else if (v < -1.0f) v = -1.0f;
                clean_pcm[i] = v;
                acc_sq += (double)v * (double)v;
                sq_prefix[i + 1] = acc_sq;
            }

            float max_rms = 0.0f;
            const double inv_frame_len_d = 1.0 / (double)HUD_FBANK_FRAME_LEN;
            for (size_t f = 0; f < max_possible_frames; f++) {
                size_t st = f * HUD_FBANK_HOP_LEN;
                double sum_sq = sq_prefix[st + HUD_FBANK_FRAME_LEN] - sq_prefix[st];
                float r = (sum_sq > 0.0) ? sqrtf((float)(sum_sq * inv_frame_len_d)) : 0.0f;
                frame_rms[f] = r;
                if (r > max_rms) max_rms = r;
            }

            if (max_rms < 0.003f) {
                [g_coreml_spk_infer_lock unlock];
                return -10;
            }

            float gate = max_rms * 0.10f;
            if (gate < 0.002f) gate = 0.002f;
            size_t active_count = 0;
            for (size_t f = 0; f < max_possible_frames; f++) {
                if (frame_rms[f] >= gate) {
                    active_starts[active_count++] = f * HUD_FBANK_HOP_LEN;
                }
            }
            if (active_count < 55) {
                [g_coreml_spk_infer_lock unlock];
                return -10;
            }

            // Center-crop active frames BEFORE running FFTs.
            const size_t *sel_starts = active_starts;
            size_t num_frames = active_count;
            if (target_frames > 0 && active_count > target_frames) {
                size_t offset = (active_count - target_frames) / 2;
                sel_starts = active_starts + offset;
                num_frames = target_frames;
            }
            size_t out_frames = (target_frames > 0) ? target_frames : num_frames;
            size_t needed_floats = out_frames * HUD_FBANK_MEL_BINS;

            if (g_coreml_spk_scratch_cap < needed_floats) {
                float *nb = (float *)realloc(g_coreml_spk_scratch_fbank, needed_floats * sizeof(float));
                if (nb == NULL) {
                    [g_coreml_spk_infer_lock unlock];
                    return -11;
                }
                g_coreml_spk_scratch_fbank = nb;
                g_coreml_spk_scratch_cap = needed_floats;
            }
            float *feats = g_coreml_spk_scratch_fbank;

            float gain_scale = 0.15f / (max_rms > 1e-5f ? max_rms : 1e-5f);
            double bin_means[HUD_FBANK_MEL_BINS];
            memset(bin_means, 0, sizeof(bin_means));

            float framed[HUD_FBANK_FFT_SIZE];
            float split_re[HUD_FBANK_HALF_FFT];
            float split_im[HUD_FBANK_HALF_FFT];
            DSPSplitComplex split = { split_re, split_im };
            float power_spec[HUD_FBANK_FFT_BINS];
            float mel_e[HUD_FBANK_MEL_BINS];
            const int mel_bins_i = HUD_FBANK_MEL_BINS;
            const float eps = FLT_EPSILON;

            for (size_t t = 0; t < num_frames; t++) {
                const float *slice = clean_pcm + sel_starts[t];
                float raw_mean = 0.0f;
                vDSP_meanv(slice, 1, &raw_mean, HUD_FBANK_FRAME_LEN);
                float dc = raw_mean * gain_scale;

                float cur0 = slice[0] * gain_scale - dc;
                framed[0] = (cur0 - 0.97f * cur0) * g_vdsp_povey[0];
                float prev = cur0;
                for (int i = 1; i < HUD_FBANK_FRAME_LEN; i++) {
                    float cur = slice[i] * gain_scale - dc;
                    framed[i] = (cur - 0.97f * prev) * g_vdsp_povey[i];
                    prev = cur;
                }
                memset(framed + HUD_FBANK_FRAME_LEN, 0, (HUD_FBANK_FFT_SIZE - HUD_FBANK_FRAME_LEN) * sizeof(float));

                // 512-point real-to-complex FFT via Apple Accelerate vDSP.
                // Note: vDSP_fft_zrip scales output by 2.0 (0.25x is pre-folded into g_vdsp_mel_weights)
                // and packs Nyquist (k=256) in split_im[0].
                vDSP_ctoz((const DSPComplex *)framed, 2, &split, 1, HUD_FBANK_HALF_FFT);
                vDSP_fft_zrip(g_vdsp_fft_setup, &split, 1, HUD_FBANK_FFT_LOG2, kFFTDirection_Forward);

                vDSP_zvmags(&split, 1, power_spec, 1, HUD_FBANK_HALF_FFT);
                power_spec[0] = split_re[0] * split_re[0];
                power_spec[HUD_FBANK_HALF_FFT] = split_im[0] * split_im[0];

                for (int b = 0; b < HUD_FBANK_MEL_BINS; b++) {
                    HudMelFilterSpan sp = g_vdsp_mel_spans[b];
                    float e = 0.0f;
                    if (sp.len > 0) {
                        vDSP_dotpr(power_spec + sp.start_bin, 1, g_vdsp_mel_weights + sp.offset, 1, &e, (vDSP_Length)sp.len);
                    }
                    mel_e[b] = e > eps ? e : eps;
                }
                float *row = feats + t * HUD_FBANK_MEL_BINS;
                vvlogf(row, mel_e, &mel_bins_i);
                for (int b = 0; b < HUD_FBANK_MEL_BINS; b++) {
                    bin_means[b] += (double)row[b];
                }
            }

            // Per-utterance CMN mean subtraction.
            double inv_t = 1.0 / (double)num_frames;
            float neg_means[HUD_FBANK_MEL_BINS];
            for (int b = 0; b < HUD_FBANK_MEL_BINS; b++) {
                neg_means[b] = (float)(-(bin_means[b] * inv_t));
            }
            for (size_t t = 0; t < num_frames; t++) {
                float *row = feats + t * HUD_FBANK_MEL_BINS;
                vDSP_vadd(row, 1, neg_means, 1, row, 1, HUD_FBANK_MEL_BINS);
            }

            // Reflect/mirror-tile shorter utterances in-place from back-to-front or sequentially
            // (since t >= num_frames only reads src_t < num_frames, sequential writes never alias!).
            if (out_frames > num_frames) {
                if (num_frames == 1) {
                    for (size_t t = 1; t < out_frames; t++) {
                        memcpy(feats + t * HUD_FBANK_MEL_BINS, feats, HUD_FBANK_MEL_BINS * sizeof(float));
                    }
                } else {
                    size_t period = 2 * (num_frames - 1);
                    for (size_t t = num_frames; t < out_frames; t++) {
                        size_t phase = t % period;
                        size_t src_t = (phase < num_frames) ? phase : (period - phase);
                        memcpy(
                            feats + t * HUD_FBANK_MEL_BINS,
                            feats + src_t * HUD_FBANK_MEL_BINS,
                            HUD_FBANK_MEL_BINS * sizeof(float)
                        );
                    }
                }
            }

            int32_t res = hud_coreml_run_fbank_locked(feats, out_frames, HUD_FBANK_MEL_BINS, out_emb, max_out_len);
            [g_coreml_spk_infer_lock unlock];
            return res;
        }
    }
    return -1;
}

int32_t hud_macos_coreml_speaker_embed(
    const float *pcm,
    size_t pcm_len,
    float *out_emb,
    size_t max_out_len
) {
    if (pcm == NULL || pcm_len == 0 || out_emb == NULL || max_out_len == 0) {
        return -1;
    }
    if (@available(macOS 12.0, *)) {
        hud_coreml_spk_init_lock();
        @autoreleasepool {
            [g_coreml_spk_lock lock];
            MLModel *model = g_coreml_spk_model;
            NSString *inputName = g_coreml_spk_input_name;
            NSString *outputName = g_coreml_spk_output_name;
            NSInteger inputRank = g_coreml_spk_input_rank;
            NSInteger fixedLen = g_coreml_spk_fixed_len;
            NSInteger minLen = g_coreml_spk_min_len;
            NSInteger maxLen = g_coreml_spk_max_len;
            [g_coreml_spk_lock unlock];

            if (model == nil || inputName == nil || outputName == nil) {
                return -2;
            }

            // Cap dynamic waveforms to 10s @ 16kHz and honor model range bounds if declared.
            size_t targetLen = (fixedLen > 0) ? (size_t)fixedLen : MIN(pcm_len, (size_t)160000);
            if (fixedLen == 0) {
                if (minLen > 0 && targetLen < (size_t)minLen) {
                    targetLen = (size_t)minLen;
                }
                if (maxLen > 0 && targetLen > (size_t)maxLen) {
                    targetLen = (size_t)maxLen;
                }
            }
            NSInteger effectiveRank = inputRank > 0 ? inputRank : 1;
            NSMutableArray<NSNumber *> *shape = [NSMutableArray arrayWithCapacity:(NSUInteger)effectiveRank];
            for (NSInteger d = 0; d < effectiveRank - 1; d++) {
                [shape addObject:@1];
            }
            [shape addObject:@(targetLen)];

            NSError *err = nil;
            MLMultiArray *inputArr = [[MLMultiArray alloc] initWithShape:shape
                                                                dataType:MLMultiArrayDataTypeFloat32
                                                                   error:&err];
            if (inputArr == nil) {
                return -3;
            }

            float *dst = (float *)inputArr.dataPointer;
            if (dst == NULL) {
                return -4;
            }
            if (pcm_len >= targetLen) {
                // Center-crop if fixed model expects fewer samples than captured utterance.
                size_t offset = (pcm_len - targetLen) / 2;
                memcpy(dst, pcm + offset, targetLen * sizeof(float));
            } else {
                memcpy(dst, pcm, pcm_len * sizeof(float));
                memset(dst + pcm_len, 0, (targetLen - pcm_len) * sizeof(float));
            }

            MLFeatureValue *inputVal = [MLFeatureValue featureValueWithMultiArray:inputArr];
            err = nil;
            MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{ inputName: inputVal }
                             error:&err];
            if (provider == nil) {
                return -5;
            }

            err = nil;
            id<MLFeatureProvider> prediction = [model predictionFromFeatures:provider error:&err];
            if (prediction == nil) {
                return -6;
            }

            MLFeatureValue *outVal = [prediction featureValueForName:outputName];
            return hud_coreml_copy_output_array(outVal.multiArrayValue, out_emb, max_out_len);
        }
    }
    return -1;
}

// ---------------------------------------------------------------------------
// Native macOS Local Text-to-Speech (AVSpeechSynthesizer)
// ---------------------------------------------------------------------------

static _Atomic int32_t g_hud_tts_pending = 0;
static _Atomic uint64_t g_hud_tts_gen = 0;
static _Atomic int64_t g_hud_tts_last_finished_ms = 0;
static AVSpeechSynthesizer *g_hud_tts_synth = nil;
static AVSpeechSynthesisVoice *g_hud_tts_cached_voice = nil;
static bool g_hud_tts_voice_resolved = false;

static int64_t hud_tts_now_ms(void) {
    return (int64_t)([[NSProcessInfo processInfo] systemUptime] * 1000.0);
}

@interface HudTtsDelegate : NSObject <AVSpeechSynthesizerDelegate>
@end

@implementation HudTtsDelegate

- (void)speechSynthesizer:(AVSpeechSynthesizer *)synthesizer
  didFinishSpeechUtterance:(AVSpeechUtterance *)utterance {
    (void)synthesizer;
    (void)utterance;
    int32_t prev = atomic_fetch_sub(&g_hud_tts_pending, 1);
    if (prev <= 1) {
        atomic_store(&g_hud_tts_pending, 0);
        atomic_store(&g_hud_tts_last_finished_ms, hud_tts_now_ms());
    }
}

- (void)speechSynthesizer:(AVSpeechSynthesizer *)synthesizer
  didCancelSpeechUtterance:(AVSpeechUtterance *)utterance {
    (void)synthesizer;
    (void)utterance;
    int32_t prev = atomic_fetch_sub(&g_hud_tts_pending, 1);
    if (prev <= 1) {
        atomic_store(&g_hud_tts_pending, 0);
        atomic_store(&g_hud_tts_last_finished_ms, hud_tts_now_ms());
    }
}

@end

static HudTtsDelegate *g_hud_tts_delegate = nil;

static dispatch_queue_t hud_tts_queue(void) {
    static dispatch_queue_t q = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        q = dispatch_queue_create("com.computerhud.tts", DISPATCH_QUEUE_SERIAL);
    });
    return q;
}

static AVSpeechSynthesisVoice *hud_tts_select_best_voice(void) {
    if (g_hud_tts_voice_resolved) {
        return g_hud_tts_cached_voice;
    }
    g_hud_tts_voice_resolved = true;

    NSArray<AVSpeechSynthesisVoice *> *voices = [AVSpeechSynthesisVoice speechVoices];
    NSSet<NSString *> *preferredNames = [NSSet setWithArray:@[
        @"Zoe", @"Ava", @"Samantha", @"Nicky", @"Allison", @"Alex", @"Daniel", @"Evan", @"Karen"
    ]];
    NSSet<NSString *> *noveltyNames = [NSSet setWithArray:@[
        @"Albert", @"Bad News", @"Bahh", @"Bells", @"Boing", @"Bubbles", @"Cellos",
        @"Eddy", @"Flo", @"Good News", @"Grandma", @"Grandpa", @"Jester", @"Kathy",
        @"Organ", @"Ralph", @"Reed", @"Rocko", @"Sandy", @"Shelley", @"Superstar",
        @"Trinoids", @"Whisper", @"Wobble", @"Zarvox"
    ]];

    AVSpeechSynthesisVoice *best = nil;
    int bestScore = -1;

    for (AVSpeechSynthesisVoice *voice in voices) {
        NSString *lang = voice.language ?: @"";
        if (![lang hasPrefix:@"en"]) {
            continue;
        }
        NSString *name = voice.name ?: @"";
        if ([noveltyNames containsObject:name]) {
            continue;
        }

        int score = 0;
        if ([lang isEqualToString:@"en-US"]) {
            score += 40;
        } else if ([lang hasPrefix:@"en-"]) {
            score += 20;
        }

        // Default = 1, Enhanced = 2, Premium = 3 (on macOS 13+).
        NSInteger quality = (NSInteger)voice.quality;
        score += (int)quality * 30;

        if ([preferredNames containsObject:name]) {
            score += 18;
        }
        if ([name isEqualToString:@"Zoe"] || [name isEqualToString:@"Ava"] ||
            [name isEqualToString:@"Samantha"]) {
            score += 8;
        }

        if (score > bestScore) {
            bestScore = score;
            best = voice;
        }
    }

    if (best == nil) {
        best = [AVSpeechSynthesisVoice voiceWithLanguage:@"en-US"];
    }
    g_hud_tts_cached_voice = best;
    return best;
}

static AVSpeechSynthesizer *hud_tts_ensure_synth(void) {
    if (g_hud_tts_synth == nil) {
        g_hud_tts_synth = [[AVSpeechSynthesizer alloc] init];
        g_hud_tts_delegate = [[HudTtsDelegate alloc] init];
        g_hud_tts_synth.delegate = g_hud_tts_delegate;
    }
    return g_hud_tts_synth;
}

bool hud_tts_speak_chunk(const char *utf8_text, float rate_multiplier) {
    if (utf8_text == NULL || utf8_text[0] == '\0') {
        return false;
    }
    NSString *text = [[NSString alloc] initWithUTF8String:utf8_text];
    if (text == nil || text.length == 0) {
        return false;
    }

    uint64_t expectedGen = atomic_load(&g_hud_tts_gen);
    atomic_fetch_add(&g_hud_tts_pending, 1);

    dispatch_async(hud_tts_queue(), ^{
        @autoreleasepool {
            if (atomic_load(&g_hud_tts_gen) != expectedGen) {
                int32_t prev = atomic_fetch_sub(&g_hud_tts_pending, 1);
                if (prev <= 1) {
                    atomic_store(&g_hud_tts_pending, 0);
                }
                return;
            }
            AVSpeechSynthesizer *synth = hud_tts_ensure_synth();
            AVSpeechUtterance *utterance = [AVSpeechUtterance speechUtteranceWithString:text];
            AVSpeechSynthesisVoice *voice = hud_tts_select_best_voice();
            if (voice != nil) {
                utterance.voice = voice;
            }
            float mult = rate_multiplier > 0.1f ? rate_multiplier : 1.08f;
            float rate = AVSpeechUtteranceDefaultSpeechRate * mult;
            if (rate < AVSpeechUtteranceMinimumSpeechRate) {
                rate = AVSpeechUtteranceMinimumSpeechRate;
            } else if (rate > AVSpeechUtteranceMaximumSpeechRate) {
                rate = AVSpeechUtteranceMaximumSpeechRate;
            }
            utterance.rate = rate;
            utterance.pitchMultiplier = 1.0f;
            utterance.volume = 1.0f;
            utterance.preUtteranceDelay = 0.0;
            utterance.postUtteranceDelay = 0.03;
            [synth speakUtterance:utterance];
        }
    });
    return true;
}

void hud_tts_stop(void) {
    atomic_fetch_add(&g_hud_tts_gen, 1);
    bool wasSpeaking = atomic_exchange(&g_hud_tts_pending, 0) > 0;
    if (wasSpeaking) {
        atomic_store(&g_hud_tts_last_finished_ms, hud_tts_now_ms());
    }
    dispatch_async(hud_tts_queue(), ^{
        @autoreleasepool {
            if (g_hud_tts_synth != nil && g_hud_tts_synth.isSpeaking) {
                [g_hud_tts_synth stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
                atomic_store(&g_hud_tts_last_finished_ms, hud_tts_now_ms());
            }
            atomic_store(&g_hud_tts_pending, 0);
        }
    });
}

bool hud_tts_is_speaking(void) {
    if (atomic_load(&g_hud_tts_pending) > 0) {
        return true;
    }
    return g_hud_tts_synth != nil && g_hud_tts_synth.isSpeaking;
}

int64_t hud_tts_ms_since_last_speech(void) {
    if (hud_tts_is_speaking()) {
        return 0;
    }
    int64_t last = atomic_load(&g_hud_tts_last_finished_ms);
    if (last <= 0) {
        return INT64_MAX;
    }
    int64_t now = hud_tts_now_ms();
    return now >= last ? (now - last) : 0;
}
