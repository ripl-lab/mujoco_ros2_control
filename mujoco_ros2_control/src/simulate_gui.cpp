/**
 * @file simulate_gui.cpp
 * @brief This file contains the wrapper for the mujoco simulate gui.
 *
 * @author Adrian Danzglock
 * @date 2023
 *
 * @license BSD 3-Clause License
 * @copyright Copyright (c) 2023, DFKI GmbH
 *
 * Redistribution and use in source and binary forms, with or without modification, are permitted
 * provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this list of conditions
 *    and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions
 *    and the following disclaimer in the documentation and/or other materials provided with the distribution.
 *
 * 3. Neither the name of DFKI GmbH nor the names of its contributors may be used to endorse or promote
 *    products derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
 * FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
 * IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF
 * THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 * This code is a modified version of the original code from DeepMind Technologies Limited.
 * https://github.com/google-deepmind/mujoco/blob/main/simulate/main.cc
 *
 * Original code licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "mujoco_ros2_control_simulate_gui/simulate_gui.hpp"
#include "simulate.cc"


namespace mujoco_simulate_gui {
    void MujocoSimulateGui::setForceArrows(
            const std::string &body_name,
            const std::array<double, 3> &applied_world,
            const std::array<double, 3> &estimated_tool,
            double scale) {
        std::lock_guard<std::mutex> lock(force_arrow_mutex_);
        force_arrow_body_ = body_name;
        applied_force_world_ = applied_world;
        estimated_force_tool_ = estimated_tool;
        force_arrow_scale_ = scale;
    }

    void MujocoSimulateGui::init(mjModel_ *model, mjData_ *data) {
        m = model;
        d = data;

        mjv_defaultCamera(&cam);

        mjv_defaultOption(&opt);

        mjv_defaultPerturb(&pert);

        // simulate object encapsulates the UI
        sim = std::make_unique<mj::Simulate>(
                std::make_unique<mj::GlfwAdapter>(),
                &cam, &opt, &pert, /* is_passive = */ false
        );

        sim->platform_ui->SetWindowTitle("MuJoCo ROS2");

        sim->mnew_ = m;
        sim->dnew_ = d;
        mju::strcpy_arr(sim->filename, "MuJoCo ROS2");

        InitializeProfiler(sim.get());
        InitializeSensor(sim.get());

        if (!sim->is_passive_) {
            mjv_defaultScene(&sim->scn);
            mjv_makeScene(m, &sim->scn, sim->kMaxGeom);
        }

        if (!sim->platform_ui->IsGPUAccelerated()) {
            sim->scn.flags[mjRND_SHADOW] = 0;
            sim->scn.flags[mjRND_REFLECTION] = 0;
        }

        // select default font
        int fontscale = ComputeFontScale(*sim->platform_ui);
        sim->font = fontscale/50 - 1;

        // make empty context
        sim->platform_ui->RefreshMjrContext(sim->m_, fontscale);

        // init state and uis
        std::memset(&sim->uistate, 0, sizeof(mjuiState));
        std::memset(&sim->ui0, 0, sizeof(mjUI));
        std::memset(&sim->ui1, 0, sizeof(mjUI));

        auto [buf_width, buf_height] = sim->platform_ui->GetFramebufferSize();
        sim->uistate.nrect = 1;
        sim->uistate.rect[0].width = buf_width;
        sim->uistate.rect[0].height = buf_height;

        sim->ui0.spacing = mjui_themeSpacing(sim->spacing);
        sim->ui0.color = mjui_themeColor(sim->color);
        sim->ui0.predicate = UiPredicate;
        sim->ui0.rectid = 1;
        sim->ui0.auxid = 0;

        sim->ui1.spacing = mjui_themeSpacing(sim->spacing);
        sim->ui1.color = mjui_themeColor(sim->color);
        sim->ui1.predicate = UiPredicate;
        sim->ui1.rectid = 2;
        sim->ui1.auxid = 1;

        // set GUI adapter callbacks
        sim->uistate.userdata = sim.get();
        sim->platform_ui->SetEventCallback(UiEvent);
        sim->platform_ui->SetLayoutCallback(UiLayout);

        // populate uis with standard sections
        sim->ui0.userdata = sim.get();
        sim->ui1.userdata = sim.get();
        mjui_add(&sim->ui0, defFile);
        mjui_add(&sim->ui0, sim->def_option);
        mjui_add(&sim->ui0, sim->def_simulation);
        mjui_add(&sim->ui0, sim->def_watch);
        UiModify(&sim->ui0, &sim->uistate, &sim->platform_ui->mjr_context());
        UiModify(&sim->ui1, &sim->uistate, &sim->platform_ui->mjr_context());

        // set VSync to initial value
        sim->platform_ui->SetVSync(sim->vsync);

        // Loading creates render targets and must happen after the OpenGL
        // context and UI framebuffer have been initialized.
        sim->LoadOnRenderThread();

        // anchor wall/sim time for measured-slowdown computation
        wall_start_ = std::chrono::steady_clock::now();
        sim_start_time_ = d->time;
        sim->last_fps_update_ = mj::Simulate::Clock::now();
        sim->frames_ = 0;

        ui_window = glfwGetCurrentContext();
    }

    void MujocoSimulateGui::terminate() {
        sim.reset();
    }

    void MujocoSimulateGui::applyPerturbation() {
        if (!sim || !m || !d) return;

        // Simulate::Sync processes picking and mouse motion on the render
        // thread. Apply the resulting perturbation on the physics thread, just
        // as MuJoCo's stock PhysicsLoop does. This keeps a drag active at the
        // simulation rate even when rendering is slower than mj_step.
        mjv_applyPerturbPose(m, d, &pert, 0);
        mjv_applyPerturbForce(m, d, &pert);
    }

    void MujocoSimulateGui::update() {
        glfwMakeContextCurrent(ui_window);
        {
            const mujoco::MutexLock lock(sim->mtx);
            sim->platform_ui->PollEvents();

            // Intercept reset: defer to sim thread to avoid data race
            if (sim->pending_.reset && reset_requested_) {
                sim->pending_.reset = false;
                reset_requested_->store(true, std::memory_order_release);
            }

            sim->Sync();

            std::lock_guard<std::mutex> arrow_lock(force_arrow_mutex_);
            const int body_id = mj_name2id(m, mjOBJ_BODY, force_arrow_body_.c_str());
            if (body_id >= 0) {
                auto append_arrow = [&](const std::array<double, 3> &force_world,
                                        const float rgba[4],
                                        const mjtNum start[3]) {
                    const double magnitude = std::sqrt(
                        force_world[0] * force_world[0] +
                        force_world[1] * force_world[1] +
                        force_world[2] * force_world[2]);
                    if (magnitude < 1e-6 || sim->scn.ngeom >= sim->scn.maxgeom) return;
                    mjtNum end[3] = {
                        start[0] + force_arrow_scale_ * force_world[0],
                        start[1] + force_arrow_scale_ * force_world[1],
                        start[2] + force_arrow_scale_ * force_world[2]};
                    mjvGeom *geom = sim->scn.geoms + sim->scn.ngeom++;
                    mjv_initGeom(geom, mjGEOM_ARROW, nullptr, nullptr, nullptr, rgba);
                    // mjv_initGeom intentionally initializes only the geometry and
                    // material fields.  A scene slot can still contain metadata
                    // from the model geom that occupied it on the previous frame.
                    // Mark this explicitly as a decoration so category filtering,
                    // picking and segmentation treat it consistently every frame.
                    geom->objtype = mjOBJ_UNKNOWN;
                    geom->objid = -1;
                    geom->category = mjCAT_DECOR;
                    geom->segid = -1;
                    mjv_connector(geom, mjGEOM_ARROW, 0.015, start, end);
                };

                const mjtNum *rotation = d->xmat + 9 * body_id;
                const mjtNum *body_position = d->xpos + 3 * body_id;
                // Keep both arrows at the tool, but separate them along the
                // tool-frame Y axis to prevent overlapping arrow surfaces from
                // fighting for the same depth-buffer pixels.
                constexpr mjtNum kArrowSeparation = 0.02;
                mjtNum applied_start[3];
                mjtNum estimated_start[3];
                for (int row = 0; row < 3; ++row) {
                    const mjtNum offset = kArrowSeparation * rotation[3 * row + 1];
                    applied_start[row] = body_position[row] + offset;
                    estimated_start[row] = body_position[row] - offset;
                }
                std::array<double, 3> estimated_world{};
                for (int row = 0; row < 3; ++row) {
                    for (int col = 0; col < 3; ++col) {
                        estimated_world[row] +=
                            rotation[3 * row + col] * estimated_force_tool_[col];
                    }
                }
                const float applied_color[4] = {1.0f, 0.2f, 0.05f, 1.0f};
                const float estimated_color[4] = {0.1f, 0.45f, 1.0f, 1.0f};
                append_arrow(applied_force_world_, applied_color, applied_start);
                append_arrow(estimated_world, estimated_color, estimated_start);
            }

        }
        sim->Render();

        // FPS — mirror upstream RenderLoop (refresh ~5 Hz)
        auto fps_now = mj::Simulate::Clock::now();
        ++sim->frames_;
        double fps_interval = std::chrono::duration<double>(fps_now - sim->last_fps_update_).count();
        if (fps_interval > 0.2) {
            sim->fps_ = sim->frames_ / fps_interval;
            sim->frames_ = 0;
            sim->last_fps_update_ = fps_now;
        }

        // measured RT factor — wall_elapsed / sim_elapsed since last reset.
        // Detect resets by sim time going backwards and re-anchor automatically;
        // this covers every reset path (GUI button, keybinds, key-load, scripted).
        double sim_elapsed = d->time - sim_start_time_;
        if (sim_elapsed < 0.0) {
            wall_start_ = std::chrono::steady_clock::now();
            sim_start_time_ = d->time;
            sim_elapsed = 0.0;
        }
        if (sim_elapsed > 1e-3) {
            double wall_elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall_start_).count();
            sim->measured_slowdown = static_cast<float>(wall_elapsed / sim_elapsed);
        }
    }
}
