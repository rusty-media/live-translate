// macOS helpers for the float sub that egui/winit do not offer.
#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>

// A transparent window's shadow is drawn around whatever it shows, so at 0 % background it would outline (and
// leave ghosts of) the subtitle text. Main thread only.
void vt_window_disable_shadow(const char *title) {
    NSString *wanted = [NSString stringWithUTF8String:title];
    for (NSWindow *window in [NSApp windows]) {
        if ([window.title isEqualToString:wanted]) {
            window.hasShadow = NO;
        }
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
