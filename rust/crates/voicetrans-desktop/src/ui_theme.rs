//! The desktop UI's look: colours, fonts and the few macOS-style controls every window uses. Everything here is
//! painted by egui from bundled fonts and vector shapes, so Windows and macOS get the same pixels.

use egui::{
    pos2, vec2, Align, Color32, FontFamily, FontId, Layout, Rect, Response, RichText, Rounding, Sense, Shape,
    Stroke, Ui, Vec2, WidgetInfo, WidgetType,
};

pub const BG_CANVAS: Color32 = Color32::from_rgb(22, 24, 29);
pub const BG_CARD: Color32 = Color32::from_rgb(31, 34, 41);
pub const BG_CONTROL: Color32 = Color32::from_rgb(48, 52, 62);
pub const BG_CONTROL_HOVER: Color32 = Color32::from_rgb(59, 64, 76);
pub const BG_TRACK: Color32 = Color32::from_rgb(20, 22, 27);
/// 1 px separators and card outlines (white at 9 %).
pub const HAIRLINE: Color32 = Color32::from_rgba_premultiplied(23, 23, 23, 23);
/// Switches, sliders, focus rings: anything that carries no text.
pub const ACCENT: Color32 = Color32::from_rgb(10, 132, 255);
/// Fill behind white text. `ACCENT` gives white only 3.7:1; this deeper blue gives 4.9:1.
pub const ACCENT_FILL: Color32 = Color32::from_rgb(1, 102, 246);
/// Accent used as text or as the move highlight.
pub const ACCENT_SOFT: Color32 = Color32::from_rgb(124, 176, 255);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(242, 244, 248);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(163, 171, 188);
pub const TEXT_DANGER: Color32 = Color32::from_rgb(255, 160, 155);
pub const DANGER_FILL: Color32 = Color32::from_rgb(205, 42, 42);
pub const STATUS_GREEN: Color32 = Color32::from_rgb(48, 209, 88);
pub const STATUS_AMBER: Color32 = Color32::from_rgb(255, 189, 68);

const CONTROL_ROUNDING: f32 = 7.0;
const CARD_ROUNDING: f32 = 12.0;
const SEMIBOLD: &str = "semibold";
/// Hover, press and selection transitions.
const ANIM_SECS: f32 = 0.14;

pub fn regular(size: f32) -> FontId {
    FontId::proportional(size)
}

pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(SEMIBOLD.into()))
}

/// Installs the bundled Inter (Latin and Vietnamese) for both platforms, then `fallbacks`: system fonts for the
/// characters Inter lacks, Chinese above all.
pub fn install_fonts(ctx: &egui::Context, fallbacks: Vec<(String, egui::FontData)>) {
    let mut fonts = egui::FontDefinitions::default();
    let mut chain = Vec::new();
    for (name, data) in fallbacks {
        fonts.font_data.insert(name.clone(), data);
        chain.push(name);
    }
    chain.extend(fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default());

    for (name, bytes, family) in [
        (
            "inter",
            include_bytes!("../assets/fonts/Inter-Regular.ttf").as_slice(),
            FontFamily::Proportional,
        ),
        (
            "inter-semibold",
            include_bytes!("../assets/fonts/Inter-SemiBold.ttf").as_slice(),
            FontFamily::Name(SEMIBOLD.into()),
        ),
    ] {
        fonts.font_data.insert(name.to_owned(), egui::FontData::from_static(bytes));
        let mut list = vec![name.to_owned()];
        list.extend(chain.iter().cloned());
        fonts.families.insert(family, list);
    }
    ctx.set_fonts(fonts);
}

/// Applies the theme once, at startup. The look is dark on every system setting.
pub fn apply_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|style| {
        let v = &mut style.visuals;
        *v = egui::Visuals::dark();
        v.panel_fill = BG_CANVAS;
        v.window_fill = BG_CARD;
        v.extreme_bg_color = BG_TRACK;
        v.override_text_color = Some(TEXT_PRIMARY);
        v.selection.bg_fill = ACCENT;
        v.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
        v.slider_trailing_fill = true;
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, HAIRLINE);
        for (w, fill) in [
            (&mut v.widgets.inactive, BG_CONTROL),
            (&mut v.widgets.hovered, BG_CONTROL_HOVER),
            (&mut v.widgets.active, BG_CONTROL_HOVER),
        ] {
            w.bg_fill = fill;
            w.weak_bg_fill = fill;
            w.bg_stroke = Stroke::NONE;
            w.rounding = Rounding::same(6.0);
            w.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
            w.expansion = 0.0;
        }
        style.animation_time = ANIM_SECS;
        style.spacing.item_spacing = vec2(8.0, 6.0);
        style.spacing.interact_size = vec2(40.0, 26.0);
        style.spacing.slider_width = 150.0;
        style.spacing.scroll = egui::style::ScrollStyle::floating();
    });
}

pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| egui::lerp(x as f32..=y as f32, t.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_premultiplied(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()), l(a.a(), b.a()))
}

/// A grouped-list card, with its title above it as in System Settings.
pub fn card(ui: &mut Ui, title: Option<&str>, add_contents: impl FnOnce(&mut Ui)) {
    if let Some(title) = title {
        ui.scope(|ui| {
            ui.spacing_mut().interact_size.y = 16.0;
            ui.horizontal(|ui| {
                ui.add_space(4.0);
                ui.label(RichText::new(title).font(semibold(12.0)).color(TEXT_SECONDARY));
            });
        });
    }
    egui::Frame::none()
        .fill(BG_CARD)
        .rounding(Rounding::same(CARD_ROUNDING))
        .stroke(Stroke::new(1.0_f32, HAIRLINE))
        .inner_margin(egui::Margin::symmetric(14.0, 10.0))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add_contents(ui);
        });
}

/// The hairline between two rows of a card.
pub fn separator(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 5.0), Sense::hover());
    ui.painter().hline(rect.x_range(), rect.center().y, Stroke::new(1.0_f32, HAIRLINE));
}

/// One settings row: title (and hint) on the left, its control on the right.
pub fn row(ui: &mut Ui, title: &str, hint: Option<&str>, control: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            control(ui);
            ui.add_space(8.0);
            let width = ui.available_width();
            let title = ui.painter().layout(title.to_owned(), regular(13.0), TEXT_PRIMARY, width);
            let hint = hint.map(|h| ui.painter().layout(h.to_owned(), regular(11.5), TEXT_SECONDARY, width));
            let gap = 2.0;
            let height = title.size().y + hint.as_ref().map_or(0.0, |h| h.size().y + gap);
            let (rect, _) = ui.allocate_exact_size(vec2(width, height.max(26.0)), Sense::hover());
            let top = pos2(rect.left(), rect.center().y - height / 2.0);
            let hint_top = top + vec2(0.0, title.size().y + gap);
            ui.painter().galley(top, title, TEXT_PRIMARY);
            if let Some(hint) = hint {
                ui.painter().galley(hint_top, hint, TEXT_SECONDARY);
            }
        });
    });
}

/// A [`row`] whose second line is a small pill with `tag`, then `detail`.
pub fn tagged_row(ui: &mut Ui, title: &str, tag: &str, detail: &str, control: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            control(ui);
            ui.add_space(8.0);
            let width = ui.available_width();
            let title = ui.painter().layout(title.to_owned(), regular(13.0), TEXT_PRIMARY, width);
            let tag = ui.painter().layout_no_wrap(tag.to_owned(), semibold(10.5), ACCENT_SOFT);
            let detail = ui.painter().layout_no_wrap(detail.to_owned(), regular(11.5), TEXT_SECONDARY);
            let (gap, pill) = (3.0, tag.size() + vec2(12.0, 2.0));
            let line = pill.y.max(detail.size().y);
            let height = title.size().y + gap + line;
            let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
            let middle = rect.top() + title.size().y + gap + line / 2.0;
            ui.painter().galley(rect.min, title, TEXT_PRIMARY);
            let pill = Rect::from_min_size(pos2(rect.left(), middle - pill.y / 2.0), pill);
            ui.painter().rect(pill, pill.height() / 2.0, BG_TRACK, Stroke::new(1.0_f32, HAIRLINE));
            ui.painter().galley(pill.center() - tag.size() / 2.0, tag, ACCENT_SOFT);
            let at = pos2(pill.right() + 7.0, middle - detail.size().y / 2.0);
            ui.painter().galley(at, detail, TEXT_SECONDARY);
        });
    });
}

fn focus_ring(ui: &Ui, resp: &Response, rect: Rect, rounding: f32) {
    if resp.has_focus() {
        ui.painter().rect_stroke(rect.expand(2.0), rounding + 2.0, Stroke::new(2.0_f32, ACCENT_SOFT));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonKind {
    /// The window's one main action.
    Primary,
    /// The main action while it stops something.
    Danger,
    Secondary,
    /// A secondary action that removes or quits.
    Destructive,
}

impl ButtonKind {
    /// Fill, fill on hover, label.
    pub fn colors(self) -> (Color32, Color32, Color32) {
        match self {
            Self::Primary => (ACCENT_FILL, Color32::from_rgb(0, 92, 224), Color32::WHITE),
            Self::Danger => (DANGER_FILL, Color32::from_rgb(184, 34, 34), Color32::WHITE),
            Self::Secondary => (BG_CONTROL, BG_CONTROL_HOVER, TEXT_PRIMARY),
            Self::Destructive => (BG_CONTROL, BG_CONTROL_HOVER, TEXT_DANGER),
        }
    }
}

/// Fades and ignores clicks inside `Ui::add_enabled_ui(false, …)`.
pub fn button(ui: &mut Ui, label: &str, kind: ButtonKind) -> Response {
    let main = matches!(kind, ButtonKind::Primary | ButtonKind::Danger);
    let (fill, hover_fill, text) = kind.colors();
    let font = if main { semibold(13.0) } else { regular(12.5) };
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font, text);
    let size = if main {
        vec2((galley.size().x + 32.0).max(132.0), 32.0)
    } else {
        vec2(galley.size().x + 24.0, 26.0)
    };
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, resp.enabled(), label));
    let hover = ui.ctx().animate_bool_with_time(resp.id.with("hover"), resp.hovered(), ANIM_SECS);
    let mut fill = lerp_color(fill, hover_fill, hover);
    if resp.is_pointer_button_down_on() {
        fill = lerp_color(fill, Color32::BLACK, 0.18);
    }
    ui.painter().rect(rect, CONTROL_ROUNDING, fill, Stroke::new(1.0_f32, HAIRLINE));
    ui.painter().galley(rect.center() - galley.size() / 2.0, galley, text);
    focus_ring(ui, &resp, rect, CONTROL_ROUNDING);
    resp
}

/// macOS switch. Returns whether the user flipped it.
pub fn switch(ui: &mut Ui, on: &mut bool, label: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(36.0, 20.0), Sense::click());
    let clicked = resp.clicked();
    if clicked {
        *on = !*on;
    }
    resp.widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, true, *on, label));
    let t = ui.ctx().animate_bool_with_time(resp.id, *on, ANIM_SECS);
    let off = if resp.hovered() { BG_CONTROL_HOVER } else { BG_CONTROL };
    let radius = rect.height() / 2.0;
    ui.painter().rect(rect, radius, lerp_color(off, ACCENT, t), Stroke::new(1.0_f32, HAIRLINE));
    let x = egui::lerp(rect.left() + radius..=rect.right() - radius, t);
    ui.painter().circle_filled(pos2(x, rect.center().y), radius - 2.0, Color32::WHITE);
    focus_ring(ui, &resp, rect, radius);
    clicked
}

/// macOS segmented control with a sliding thumb. `full_width` stretches it over the available width. Returns the
/// segment the user picked, if it is not the current one.
pub fn segmented(ui: &mut Ui, id: &str, labels: &[&str], selected: usize, full_width: bool) -> Option<usize> {
    let font = if full_width { semibold(12.5) } else { regular(12.5) };
    let galleys: Vec<_> = labels
        .iter()
        .map(|l| ui.painter().layout_no_wrap((*l).to_owned(), font.clone(), Color32::PLACEHOLDER))
        .collect();
    let pad = 2.0;
    let widths: Vec<f32> = if full_width {
        vec![(ui.available_width() - 2.0 * pad) / labels.len() as f32; labels.len()]
    } else {
        galleys.iter().map(|g| g.size().x + 22.0).collect()
    };
    let height = if full_width { 30.0 } else { 26.0 };
    let size = vec2(widths.iter().sum::<f32>() + 2.0 * pad, height);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let id = ui.id().with(id);
    ui.painter().rect(rect, CONTROL_ROUNDING, BG_TRACK, Stroke::new(1.0_f32, HAIRLINE));

    let mut segments = Vec::with_capacity(labels.len());
    let mut x = rect.left() + pad;
    for w in &widths {
        segments.push(Rect::from_min_size(pos2(x, rect.top() + pad), vec2(*w, height - 2.0 * pad)));
        x += w;
    }
    if let Some(target) = segments.get(selected) {
        let left = ui.ctx().animate_value_with_time(id.with("x"), target.left() - rect.left(), ANIM_SECS);
        let width = ui.ctx().animate_value_with_time(id.with("w"), target.width(), ANIM_SECS);
        let thumb = Rect::from_min_size(pos2(rect.left() + left, target.top()), vec2(width, target.height()));
        ui.painter().rect(thumb, CONTROL_ROUNDING - 2.0, BG_CONTROL_HOVER, Stroke::new(1.0_f32, HAIRLINE));
    }

    let mut picked = None;
    for (i, (seg, galley)) in segments.iter().zip(galleys).enumerate() {
        let resp = ui.interact(*seg, id.with(i), Sense::click());
        resp.widget_info(|| WidgetInfo::selected(WidgetType::RadioButton, true, i == selected, labels[i]));
        let color = if i == selected || resp.hovered() { TEXT_PRIMARY } else { TEXT_SECONDARY };
        ui.painter().galley(seg.center() - galley.size() / 2.0, galley, color);
        focus_ring(ui, &resp, *seg, CONTROL_ROUNDING - 2.0);
        if resp.clicked() && i != selected {
            picked = Some(i);
        }
    }
    picked
}

/// A dot and a short state, in a pill.
pub fn status_pill(ui: &mut Ui, label: &str, dot: Color32) {
    let galley = ui.painter().layout_no_wrap(label.to_owned(), semibold(12.0), TEXT_PRIMARY);
    let (rect, resp) = ui.allocate_exact_size(vec2(galley.size().x + 34.0, 26.0), Sense::hover());
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Label, true, label));
    ui.painter().rect(rect, 13.0, BG_CARD, Stroke::new(1.0_f32, HAIRLINE));
    ui.painter().circle_filled(pos2(rect.left() + 14.0, rect.center().y), 3.5, dot);
    ui.painter().galley(pos2(rect.left() + 23.0, rect.center().y - galley.size().y / 2.0), galley, TEXT_PRIMARY);
}

/// Input level as in Sound settings: a row of small bars, `level` 0..=1.
pub fn level_meter(ui: &mut Ui, width: f32, level: f32) {
    const PITCH: f32 = 8.0;
    let (rect, _) = ui.allocate_exact_size(vec2(width, 14.0), Sense::hover());
    let count = (width / PITCH).floor().max(1.0) as usize;
    let lit = (level.clamp(0.0, 1.0) * count as f32).round() as usize;
    for i in 0..count {
        let min = pos2(rect.left() + i as f32 * PITCH, rect.top() + 1.0);
        let color = if i >= lit {
            BG_CONTROL
        } else if i as f32 >= count as f32 * 0.85 {
            STATUS_AMBER
        } else {
            STATUS_GREEN
        };
        ui.painter().rect_filled(Rect::from_min_size(min, vec2(5.0, 12.0)), 2.0, color);
    }
}

/// "component: present" with a drawn check, or a drawn cross and the word for missing.
pub fn check_item(ui: &mut Ui, label: &str, ok: bool) {
    let (text, color) = if ok {
        (label.to_owned(), TEXT_PRIMARY)
    } else {
        (format!("{label}: thiếu"), TEXT_DANGER)
    };
    let galley = ui.painter().layout_no_wrap(text.clone(), regular(12.0), color);
    let (rect, resp) = ui.allocate_exact_size(vec2(galley.size().x + 26.0, 22.0), Sense::hover());
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Label, true, &text));
    let c = pos2(rect.left() + 7.0, rect.center().y);
    let line = |points: Vec<egui::Pos2>, color| Shape::line(points, Stroke::new(1.8_f32, color));
    if ok {
        ui.painter().add(line(vec![c + vec2(-4.0, 0.5), c + vec2(-1.0, 3.5), c + vec2(4.5, -3.5)], STATUS_GREEN));
    } else {
        ui.painter().add(line(vec![c + vec2(-3.5, -3.5), c + vec2(3.5, 3.5)], TEXT_DANGER));
        ui.painter().add(line(vec![c + vec2(-3.5, 3.5), c + vec2(3.5, -3.5)], TEXT_DANGER));
    }
    ui.painter().galley(pos2(rect.left() + 18.0, rect.center().y - galley.size().y / 2.0), galley, color);
}

/// Subtitle text. `shadow` 0 is a plain selectable label; above 0 it is painted over a dark edge and a small drop
/// shadow of that strength, which keeps it readable straight on top of a bright video.
pub fn subtitle_text(ui: &mut Ui, text: &str, font: FontId, color: Color32, shadow: u8) {
    if shadow == 0 {
        ui.add(egui::Label::new(RichText::new(text).font(font).color(color)).wrap());
        return;
    }
    let unit = (font.size / 24.0).clamp(0.7, 1.6);
    let galley = ui.painter().layout(text.to_owned(), font, color, ui.available_width());
    let (rect, resp) = ui.allocate_exact_size(galley.size(), Sense::hover());
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Label, true, text));
    for (offset, strength) in shadow_offsets(unit) {
        let alpha = (shadow as f32 * strength).round() as u8;
        ui.painter().galley_with_override_text_color(
            rect.min + offset,
            galley.clone(),
            Color32::from_black_alpha(alpha),
        );
    }
    ui.painter().galley(rect.min, galley, color);
}

/// Drop shadow (first, so it lies furthest back), then a one-unit dark edge all around.
fn shadow_offsets(unit: f32) -> [(Vec2, f32); 10] {
    let d = unit * 0.75;
    [
        (vec2(0.0, 3.0 * unit), 0.25),
        (vec2(0.0, 2.0 * unit), 0.5),
        (vec2(unit, 0.0), 0.5),
        (vec2(-unit, 0.0), 0.5),
        (vec2(0.0, unit), 0.5),
        (vec2(0.0, -unit), 0.5),
        (vec2(d, d), 0.5),
        (vec2(-d, d), 0.5),
        (vec2(d, -d), 0.5),
        (vec2(-d, -d), 0.5),
    ]
}

/// Language pill (EN / ZH / JA), centred on a text line of `line_height`.
pub fn language_badge(ui: &mut Ui, code: &str, size: f32, line_height: f32) {
    let (fill, text) = badge_colors(code);
    let galley = ui.painter().layout_no_wrap(code.to_owned(), semibold(size), text);
    let pill = vec2(galley.size().x + size * 1.1, galley.size().y + 2.0);
    let (rect, resp) = ui.allocate_exact_size(vec2(pill.x, line_height.max(pill.y)), Sense::hover());
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Label, true, code));
    let pill = Rect::from_center_size(rect.center(), pill);
    ui.painter().rect_filled(pill, pill.height() / 2.0, fill);
    ui.painter().galley(pill.center() - galley.size() / 2.0, galley, text);
}

pub fn badge_colors(code: &str) -> (Color32, Color32) {
    if code == "EN" {
        (ACCENT_FILL, Color32::WHITE)
    } else {
        (ACCENT_SOFT, Color32::from_rgb(10, 22, 44))
    }
}

/// A drawn eighth note, `size` high.
pub fn music_note(ui: &mut Ui, size: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(size * 0.8, size), Sense::hover());
    let r = size * 0.17;
    let head = pos2(rect.left() + r * 1.4, rect.bottom() - r * 1.4);
    let stem_top = pos2(head.x + r * 0.9, rect.top() + size * 0.12);
    let stroke = Stroke::new((size * 0.09).max(1.2), color);
    ui.painter().circle_filled(head, r, color);
    ui.painter().line_segment([pos2(stem_top.x, head.y), stem_top], stroke);
    ui.painter().line_segment([stem_top, stem_top + vec2(size * 0.26, size * 0.22)], stroke);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luminance(c: Color32) -> f32 {
        let ch = |v: u8| {
            let v = v as f32 / 255.0;
            if v <= 0.03928 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * ch(c.r()) + 0.7152 * ch(c.g()) + 0.0722 * ch(c.b())
    }

    fn contrast(a: Color32, b: Color32) -> f32 {
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn every_text_colour_reaches_4_5_to_1_on_its_surface() {
        let mut pairs = vec![
            ("primary/hovered control", TEXT_PRIMARY, BG_CONTROL_HOVER),
            ("accent text/card", ACCENT_SOFT, BG_CARD),
            ("tag/pill", ACCENT_SOFT, BG_TRACK),
            ("danger text/card", TEXT_DANGER, BG_CARD),
        ];
        for bg in [BG_CANVAS, BG_CARD, BG_TRACK] {
            pairs.push(("primary", TEXT_PRIMARY, bg));
            pairs.push(("secondary", TEXT_SECONDARY, bg));
        }
        for kind in [ButtonKind::Primary, ButtonKind::Danger, ButtonKind::Secondary, ButtonKind::Destructive] {
            let (fill, hover, text) = kind.colors();
            pairs.push(("button", text, fill));
            pairs.push(("hovered button", text, hover));
        }
        for code in ["EN", "ZH", "JA"] {
            let (fill, text) = badge_colors(code);
            pairs.push(("badge", text, fill));
        }
        for (name, fg, bg) in pairs {
            let c = contrast(fg, bg);
            assert!(c >= 4.5, "{name}: {fg:?} on {bg:?} is only {c:.2}:1");
        }
    }

    #[test]
    fn bundled_fonts_cover_vietnamese() {
        let ctx = egui::Context::default();
        install_fonts(&ctx, Vec::new());
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            for font in [regular(13.0), semibold(13.0)] {
                ctx.fonts(|f| assert!(f.has_glyphs(&font, "Đang dịch: ẳ ễ ỗ ự ỵ Ữ — … ·")));
            }
        });
    }
}
