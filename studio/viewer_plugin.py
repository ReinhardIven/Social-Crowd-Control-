"""Hari 4: ViewerPlugin Dear ImGui untuk Force Field Crowd Navigation."""

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class ViewerPlugin(plugin.ViewerPlugin):
    """Panel kontrol Force Field & Crowd di MuJoCo Studio."""

    num_humans: int = 6
    seed: int = 42
    a_rep: float = 3.0
    b_rep: float = 0.4
    sensor_noise: float = 0.03
    telemetry: user_messages.CrowdTelemetry = user_messages.CrowdTelemetry()
    window_open: bool = True

    @messages.handler
    def on_telemetry(self, snapshot: user_messages.CrowdTelemetry) -> None:
        self.telemetry = snapshot

    def _send_config(self) -> None:
        self.viewer.send_to_sim(
            user_messages.CrowdConfig(
                num_humans=self.num_humans,
                seed=self.seed,
                a_rep=self.a_rep,
                b_rep=self.b_rep,
                sensor_noise=self.sensor_noise,
            )
        )

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        expanded, self.window_open = imgui.Begin(
            "Hari 4: Force Field Crowd###Day04CrowdWindow", self.window_open
        )
        try:
            if not expanded:
                return
            c1, self.num_humans = imgui.SliderInt("Jumlah Manusia", self.num_humans, 2, 12)
            c2, self.seed = imgui.InputInt("Seed Skenario", self.seed)
            if self.seed < 0:
                self.seed = 0
            c3, self.a_rep = imgui.SliderFloat("A_rep (kekuatan)", self.a_rep, 1.0, 10.0)
            c4, self.b_rep = imgui.SliderFloat("B_rep (jarak m)", self.b_rep, 0.2, 1.0)
            c5, self.sensor_noise = imgui.SliderFloat(
                "Noise Sensor (m)", self.sensor_noise, 0.0, 0.10
            )
            if c1 or c2 or c3 or c4 or c5:
                self._send_config()

            if imgui.Button("Reset Episode"):
                self.viewer.send_to_sim(user_messages.ResetCrowdEvent())

            imgui.Separator()
            t = self.telemetry
            imgui.TextUnformatted(f"Status        : {t.status}")
            imgui.TextUnformatted(f"Waktu         : {t.sim_time:.2f} s")
            imgui.TextUnformatted(f"Jarak ke Goal : {t.dist_goal:.2f} m")
            imgui.TextUnformatted(f"Min Clearance : {t.min_clearance:.3f} m")
            imgui.TextUnformatted(f"Perintah (v,w): ({t.v_cmd:.2f}, {t.w_cmd:.2f})")
        finally:
            imgui.End()
