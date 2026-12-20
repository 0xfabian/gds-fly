use std::sync::Arc;

use anyhow::{Context as _, Result};
use dear_imgui_rs::{
    Condition, Context, FontSource, MouseButton, MouseCursor, StyleColor, StyleVar,
    TableColumnFlags, TableFlags, Theme, ThemePreset, WindowFlags,
};
use dear_imgui_wgpu::{FramebufferExtent, WgpuInitInfo, WgpuRenderer};
use dear_imgui_winit::{HiDpiMode, WinitPlatform};
use winit::{event::WindowEvent, window::Window};

use crate::structures::StructureSet;

pub struct Interface {
    renderer: WgpuRenderer,
    platform: WinitPlatform,
    context: Context,
    panel_size: [f32; 2],
    resize: Option<ResizeDrag>,
    placements: usize,
    error: Option<String>,
}

#[derive(Clone, Copy)]
enum ResizeEdge {
    Left,
    Bottom,
    Corner,
}

#[derive(Clone, Copy)]
struct ResizeDrag {
    edge: ResizeEdge,
    start: [f32; 2],
    size: [f32; 2],
}

pub struct InterfaceFrame<'a> {
    pub window: &'a Window,
    pub texture: &'a wgpu::Texture,
    pub target: &'a wgpu::TextureView,
    pub captured: bool,
    pub fps: Option<u32>,
    pub grid: &'a str,
    pub illustrative: bool,
}

impl Interface {
    pub fn new(
        window: Arc<Window>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: wgpu::TextureFormat,
        placements: usize,
        structure_count: usize,
    ) -> Result<Self> {
        let mut context = Context::create();
        context.set_ini_filename::<std::path::PathBuf>(None)?;
        Theme {
            preset: ThemePreset::Dark,
            ..Default::default()
        }
        .apply_to_context(&mut context);
        context
            .font_atlas()
            .add_font(&[FontSource::default_vector_with_size(14.0)]);
        let style = context.style_mut();
        style.set_font_size_base(14.0);
        style.set_window_rounding(9.0);
        style.set_child_rounding(6.0);
        style.set_popup_rounding(8.0);
        style.set_frame_rounding(5.0);
        style.set_grab_rounding(4.0);
        style.set_scrollbar_rounding(6.0);
        style.set_window_border_size(1.0);
        style.set_popup_border_size(1.0);
        style.set_window_padding([8.0, 7.0]);
        style.set_frame_padding([5.0, 2.0]);
        style.set_item_spacing([5.0, 3.0]);
        style.set_cell_padding([4.0, 2.0]);
        style.set_scrollbar_size(8.0);
        for (role, shade, alpha) in [
            (StyleColor::Text, 0.92, 1.0),
            (StyleColor::TextDisabled, 0.64, 1.0),
            (StyleColor::WindowBg, 0.12, 0.98),
            (StyleColor::ChildBg, 0.12, 0.0),
            (StyleColor::PopupBg, 0.16, 0.99),
            (StyleColor::TitleBg, 0.16, 1.0),
            (StyleColor::TitleBgActive, 0.16, 1.0),
            (StyleColor::TitleBgCollapsed, 0.16, 0.95),
            (StyleColor::Border, 0.34, 0.65),
            (StyleColor::FrameBg, 0.20, 1.0),
            (StyleColor::FrameBgHovered, 0.29, 1.0),
            (StyleColor::FrameBgActive, 0.36, 1.0),
            (StyleColor::Button, 0.23, 1.0),
            (StyleColor::ButtonHovered, 0.34, 1.0),
            (StyleColor::ButtonActive, 0.42, 1.0),
            (StyleColor::CheckMark, 0.85, 1.0),
            (StyleColor::CheckboxSelectedBg, 0.33, 1.0),
            (StyleColor::SliderGrab, 0.55, 1.0),
            (StyleColor::SliderGrabActive, 0.77, 1.0),
            (StyleColor::Header, 0.23, 1.0),
            (StyleColor::HeaderHovered, 0.31, 1.0),
            (StyleColor::HeaderActive, 0.38, 1.0),
            (StyleColor::TableHeaderBg, 0.18, 1.0),
            (StyleColor::TableBorderLight, 0.27, 0.72),
            (StyleColor::TableBorderStrong, 0.30, 0.80),
            (StyleColor::Separator, 0.30, 0.8),
            (StyleColor::SeparatorHovered, 0.48, 1.0),
            (StyleColor::SeparatorActive, 0.62, 1.0),
            (StyleColor::ResizeGrip, 0.54, 0.36),
            (StyleColor::ResizeGripHovered, 0.66, 0.78),
            (StyleColor::ResizeGripActive, 0.80, 1.0),
            (StyleColor::TextSelectedBg, 0.49, 0.52),
            (StyleColor::NavCursor, 0.72, 0.85),
            (StyleColor::DragDropTarget, 0.75, 0.8),
        ] {
            style.set_color(role, [shade, shade, shade, alpha]);
        }
        let mut platform = WinitPlatform::new(&mut context)?;
        platform.attach_window(window, HiDpiMode::Default, &mut context)?;
        let renderer = WgpuRenderer::new(
            WgpuInitInfo::new(device.clone(), queue.clone(), target),
            &mut context,
        )?;
        Ok(Self {
            renderer,
            platform,
            context,
            panel_size: [390.0, (120.0 + structure_count as f32 * 22.0).max(170.0)],
            resize: None,
            placements,
            error: None,
        })
    }

    pub fn set_error(&mut self, error: Option<String>) {
        self.error = error;
    }
    pub fn set_placements(&mut self, placements: usize) {
        self.placements = placements;
    }

    pub fn event(&mut self, window: &Window, event: &WindowEvent) -> Result<()> {
        self.platform
            .handle_window_event(&mut self.context, window, event)
            .context("Handling Dear ImGui input")?;
        Ok(())
    }

    pub fn wants_mouse(&self) -> bool {
        self.context.io().want_capture_mouse()
    }

    pub fn draw(
        &mut self,
        commands: &mut wgpu::CommandEncoder,
        structures: &mut StructureSet,
        frame: InterfaceFrame<'_>,
    ) -> Result<()> {
        self.platform
            .prepare_frame(&mut self.context, frame.window)?;
        if frame.captured {
            self.context
                .io_mut()
                .add_mouse_pos_event([-f32::MAX, -f32::MAX]);
        }
        let ui = self.context.frame();
        let _alpha = frame
            .captured
            .then(|| ui.push_style_var(StyleVar::Alpha(0.60)));
        ui.window("##scene-stats")
            .position([12.0, 12.0], Condition::Always)
            .flags(
                WindowFlags::NO_TITLE_BAR
                    | WindowFlags::NO_MOUSE_INPUTS
                    | WindowFlags::NO_NAV_INPUTS
                    | WindowFlags::NO_NAV_FOCUS
                    | WindowFlags::ALWAYS_AUTO_RESIZE
                    | WindowFlags::NO_SAVED_SETTINGS,
            )
            .bg_alpha(0.78)
            .build(|| {
                ui.text(format!(
                    "FPS: {}",
                    frame.fps.map_or("--".into(), |v| v.to_string())
                ));
                ui.text(format!(
                    "{} structures | {} placements",
                    structures.styles.len(),
                    self.placements
                ));
                ui.text(format!("Grid: {}", frame.grid));
            });
        let area = ui.io().display_size();
        if frame.captured || !ui.is_mouse_down(MouseButton::Left) {
            self.resize = None;
        }
        if let Some(drag) = self.resize {
            let mouse = ui.mouse_pos();
            if ui.is_mouse_pos_valid_at(mouse) {
                if matches!(drag.edge, ResizeEdge::Left | ResizeEdge::Corner) {
                    self.panel_size[0] = drag.size[0] - (mouse[0] - drag.start[0]);
                }
                if matches!(drag.edge, ResizeEdge::Bottom | ResizeEdge::Corner) {
                    self.panel_size[1] = drag.size[1] + mouse[1] - drag.start[1];
                }
            }
        }
        self.panel_size[0] = self.panel_size[0].clamp(
            270.0_f32.min((area[0] - 24.0).max(1.0)),
            (area[0] - 24.0).max(1.0),
        );
        self.panel_size[1] = self.panel_size[1].clamp(
            170.0_f32.min((area[1] - 24.0).max(1.0)),
            (area[1] - 24.0).max(1.0),
        );
        let width = self.panel_size[0];
        let position = [(area[0] - width - 12.0).max(0.0), 12.0];
        let mut flags = WindowFlags::NO_SAVED_SETTINGS
            | WindowFlags::NO_MOVE
            | WindowFlags::NO_RESIZE
            | WindowFlags::NO_SCROLLBAR
            | WindowFlags::NO_SCROLL_WITH_MOUSE;
        if frame.captured {
            flags |= WindowFlags::NO_MOUSE_INPUTS | WindowFlags::NO_NAV_INPUTS;
        }
        ui.window("Layers")
            .position(position, Condition::Always)
            .size(self.panel_size, Condition::Always)
            .flags(flags)
            .build(|| {
                let window = ui.window_pos();
                let size = ui.window_size();
                if !frame.captured && !ui.is_window_collapsed() {
                    let mouse = ui.mouse_pos();
                    let near_left = mouse[0] >= window[0] && mouse[0] <= window[0] + 8.0;
                    let near_bottom =
                        mouse[1] >= window[1] + size[1] - 8.0 && mouse[1] <= window[1] + size[1];
                    let corner =
                        mouse[0] <= window[0] + 16.0 && mouse[1] >= window[1] + size[1] - 16.0;
                    let edge = if corner {
                        Some(ResizeEdge::Corner)
                    } else if near_left
                        && mouse[1] >= window[1] + 26.0
                        && mouse[1] <= window[1] + size[1]
                    {
                        Some(ResizeEdge::Left)
                    } else if near_bottom
                        && mouse[0] >= window[0]
                        && mouse[0] <= window[0] + size[0]
                    {
                        Some(ResizeEdge::Bottom)
                    } else {
                        None
                    };
                    if let Some(edge) = self
                        .resize
                        .map(|drag| drag.edge)
                        .or(edge.filter(|_| ui.is_window_hovered()))
                    {
                        ui.set_mouse_cursor(Some(match edge {
                            ResizeEdge::Left => MouseCursor::ResizeEW,
                            ResizeEdge::Bottom => MouseCursor::ResizeNS,
                            ResizeEdge::Corner => MouseCursor::ResizeNESW,
                        }));
                        if self.resize.is_none() && ui.is_mouse_clicked(MouseButton::Left) {
                            self.resize = Some(ResizeDrag {
                                edge,
                                start: mouse,
                                size: self.panel_size,
                            });
                        }
                    }
                    let draw = ui.get_window_draw_list();
                    for offset in [4.0, 8.0, 12.0] {
                        draw.add_line(
                            [window[0] + 3.0, window[1] + size[1] - 3.0 - offset],
                            [window[0] + 3.0 + offset, window[1] + size[1] - 3.0],
                            [0.64, 0.64, 0.64, 0.52],
                        )
                        .build();
                    }
                }
                ui.text_disabled(if frame.illustrative {
                    "Illustrative stack   /   Bottom to top"
                } else {
                    "Technology stack   /   Bottom to top"
                });
                structures.dirty |= ui.slider_f32("Explode", &mut structures.explode, 0.0, 16.0);
                ui.separator();
                let mut all_visible = structures.styles.iter().all(|style| style.visible);
                if ui.checkbox("All##visible", &mut all_visible) {
                    for style in &mut structures.styles {
                        if style.visible != all_visible {
                            style.visible = all_visible;
                            structures.dirty = true;
                        }
                    }
                }
                ui.separator();
                let table_height = ui.content_region_avail()[1].max(1.0);
                if let Some(_table) = ui.begin_table_with_sizing(
                    "Structure stack",
                    2,
                    TableFlags::BORDERS_INNER_H | TableFlags::SCROLL_Y,
                    [0.0, table_height],
                    0.0,
                ) {
                    ui.table_setup_column_fixed_width("Visibility", TableColumnFlags::NONE, 26.0);
                    ui.table_setup_column("Structure", TableColumnFlags::NONE, None);
                    for style in &mut structures.styles {
                        let _id = ui.push_id(&style.id);
                        ui.table_next_row();
                        ui.table_next_column();
                        ui.set_cursor_pos([ui.cursor_pos_x() + 2.0, ui.cursor_pos_y() + 2.0]);
                        {
                            let _small = ui.push_style_var(StyleVar::FramePadding([0.0, 0.0]));
                            structures.dirty |= ui.checkbox("##visible", &mut style.visible);
                        }
                        ui.table_next_column();
                        let swatch = ui.cursor_screen_pos();
                        let edge = ui.frame_height() - 3.0;
                        ui.get_window_draw_list()
                            .add_rect(
                                [swatch[0], swatch[1] + 1.5],
                                [swatch[0] + edge, swatch[1] + 1.5 + edge],
                                [
                                    style.color[0],
                                    style.color[1],
                                    style.color[2],
                                    style.opacity,
                                ],
                            )
                            .rounding(3.0)
                            .filled(true)
                            .build();
                        ui.dummy([edge, ui.frame_height()]);
                        ui.same_line();
                        ui.text(&style.name);
                    }
                }
            });
        if let Some(error) = &self.error {
            ui.window("Technology error")
                .position([12.0, 130.0], Condition::Always)
                .size([420.0, 0.0], Condition::Always)
                .flags(
                    WindowFlags::NO_MOVE | WindowFlags::NO_RESIZE | WindowFlags::NO_SAVED_SETTINGS,
                )
                .build(|| ui.text_wrapped(error));
        }
        drop(_alpha);
        if !frame.captured {
            self.platform.prepare_render(ui, frame.window)?;
        }
        let pending = self.context.render(self.renderer.renderer_consumer()?);
        let mut pass = commands.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Dear ImGui"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: frame.target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        self.renderer.render(
            pending,
            &mut pass,
            FramebufferExtent::from_texture(frame.texture),
        )?;
        Ok(())
    }
}

impl Drop for Interface {
    fn drop(&mut self) {
        let _ = self.renderer.shutdown(&mut self.context);
    }
}
