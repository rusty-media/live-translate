// macOS helpers for the float sub that egui/winit do not offer.
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>

// Keeps the window called `title` above everything, on every Space and monitor; over other apps' full-screen windows
// too if it was created as below. Returns whether the window exists yet. Cheap to call again: it only changes what differs, so callers
// can re-apply it whenever AppKit or winit may have touched the window. Main thread only.
int vt_window_float_everywhere(const char *title) {
    NSString *wanted = [NSString stringWithUTF8String:title];
    const NSWindowCollectionBehavior everywhere =
        NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary |
        NSWindowCollectionBehaviorStationary | NSWindowCollectionBehaviorIgnoresCycle;
    int found = 0;
    for (NSWindow *window in [NSApp windows]) {
        if (![window.title isEqualToString:wanted]) {
            continue;
        }
        found = 1;
        if (window.level != NSScreenSaverWindowLevel) {
            window.level = NSScreenSaverWindowLevel;
        }
        if (window.hidesOnDeactivate) {
            window.hidesOnDeactivate = NO;
        }
        // A transparent window's shadow is drawn around whatever it shows, so at 0 % background it would outline
        // (and leave ghosts of) the subtitle text.
        if (window.hasShadow) {
            window.hasShadow = NO;
        }
        if ((window.collectionBehavior & everywhere) != everywhere) {
            window.collectionBehavior = everywhere;
        }
    }
    return found;
}

// macOS keeps the windows of a regular (Dock) app out of other apps' full-screen Spaces, whatever their level and
// behavior. A window *created* while its app is an accessory is let in, and stays in once the app is regular again
// (checked on macOS 14; changing the policy around an existing window does nothing). So: `begin`, create the window,
// `end`. The Dock icon is only gone in between. Main thread only.
static BOOL policySwitched = NO;
static BOOL wasActive = NO;

void vt_float_creation_begin(void) {
    if (policySwitched || NSApp.activationPolicy != NSApplicationActivationPolicyRegular) {
        return;
    }
    wasActive = NSApp.active;
    policySwitched = [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
}

void vt_float_creation_end(void) {
    if (!policySwitched) {
        return;
    }
    policySwitched = NO;
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    if (wasActive) {
        [NSApp activateIgnoringOtherApps:YES]; // becoming an accessory gave up the focus
    }
}

// Left button state and pointer position, in points from the main display's top-left corner. It reads state, not
// events, so unlike an event tap it needs no Accessibility permission. Any thread.
int vt_mouse_state(double *x, double *y) {
    CGEventRef event = CGEventCreate(NULL);
    if (event) {
        CGPoint p = CGEventGetLocation(event);
        *x = p.x;
        *y = p.y;
        CFRelease(event);
    }
    return CGEventSourceButtonState(kCGEventSourceStateCombinedSessionState, kCGMouseButtonLeft) ? 1 : 0;
}
