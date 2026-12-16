import numpy as np; from matplotlib.colors import LinearSegmentedColormap
from .env_generators import Env_generators

class Env_preprocessing(Env_generators):

    def preprocess_env(self):
        self.pre_ctx_dims = 2 
        self.test_set = True # default true 
        self.skip_inference = self.mode in ("RL", "oracle") # skip inference during training that does not use Bayesian beliefs

        self.V_num = 1 + 2 * self.realization_num # enables probabilities to go 'out of bounds' of the likelihood during roll
        self.Z_num = max(1, self.ctx_num * (self.ctx_num-1))
        self.ctx_to_the_state = self.ctx_num ** self.state_num
        self.R_to_the_ctx = self.realization_num ** self.ctx_num
        self.ctx_realization_num = self.ctx_num * self.realization_num

        # Pre-allocate arrays and dimensions for various parameters.
        self.ctx_range = np.arange(self.ctx_num)
        self.obs_range = np.arange(self.obs_num)
        self.step_range = np.arange(self.step_num)
        self.state_range = np.arange(self.state_num)
        self.batch_range = np.arange(self.batch_num)
        self.roll_realization_range = np.arange(self.V_num)
        self.realization_range = np.arange(self.realization_num)          
        self.state_to_the_ctx_range = self.state_num ** self.ctx_range
        self.R_to_the_ctx_range = self.realization_num ** self.ctx_range

        V_range = self.likelihood_temp * np.sin(np.linspace(-1, 1, self.V_num + 1)[1:] * np.pi * self.likelihood_freq)
        V_range = V_range + self.V_offset_value(V_range)
        self.roll_V_range = np.zeros((self.realization_num, self.V_num))
        for r in range(self.realization_num):
            self.roll_V_range[r, :] = np.roll(V_range, r)

        # Define useful shapes for array generation.
        self.state_obs_dims = (self.state_num, self.obs_num)
        self.batch_ctx_dims = (self.batch_num, self.ctx_num)
        self.batch_obs_dims = (self.batch_num, self.obs_num)
        self.batch_step_dims = (self.batch_num, self.step_num)
        self.ctx_dims = tuple([self.realization_num] * self.ctx_num)
        self.ctx_realization_dims = (self.ctx_num, self.realization_num)
        self.BSCR_dims = (*self.batch_step_dims, *self.ctx_realization_dims)
        self.Z_dims = (*self.batch_obs_dims, self.Z_num)
        self.V_dims = (*self.Z_dims, self.realization_num)        
        self.L_dims = (*self.batch_obs_dims, *self.ctx_dims)
        
        # Pre-allocate arrays for future use.
        self.particle_traj = np.zeros((*self.batch_step_dims, self.ctx_num))
        self.flow_count = np.zeros((2, self.obs_num, self.realization_num, self.realization_num))
        self.flow_grid = np.zeros((2, self.obs_num, self.realization_num, self.realization_num, 2))
        self.ctx_inds, self.ctx_vals = [np.zeros(self.batch_ctx_dims, dtype=int) for _ in range(2)]

        # Preprocess plotting, flow.
        self.joint_col = "C0"
        self.goal_col = '#78c765'
        self.naive_col = "#A9A9A9"
        self.agent_titles = ["joint", "naive"]
        self.agent_cols = [self.joint_col, self.naive_col]
        self.joint_map = LinearSegmentedColormap.from_list("c", [(1, 1, 1, 0), self.joint_col])
        self.naive_map = LinearSegmentedColormap.from_list("c", [(1, 1, 1, 0), self.naive_col])
        self.agent_col_maps = [self.joint_map, self.naive_map]

    def V_offset_value(self, V_range):
        """likelihood_V_offset (2026-12-16): the constant added to V_range, the same for every episode and variable.
        Why: the R realizations read only R consecutive of the V_num = 2R + 1 points of V_range (about half of the
        sinusoid's cycle), starting where z = <k, q> puts them; z between random unit embeddings sits near 0, where that
        half is mostly positive. A pair's logit term is the product of two such half-cycle means, +0.33 per pair at the
        defaults, so the logit drifts upward with the number of pairs and the observations saturate as ctx_num grows
        (share of 1s .55 / .60 / .65 / .73 / .85 / .97 at ctx_num 2 / 3 / 4 / 6 / 10 / 20).
        'centered' (default): minus the mean over realizations of V(x; z), averaged over the distribution of z for
        independent random unit vectors (density ~ (1 - z^2)^((KQ_dim - 3) / 2), times sqrt(KQ_dim / z_ref_dim) with
        scale_z_env). A pair's term then has mean (E[mean_x V] + offset)^2 = 0 over episodes: no drift (the per-episode
        sum over pairs still spreads like a random walk). A number is used as is; 0 is the paper's construction."""
        off = getattr(self, "likelihood_V_offset", "centered")
        if off != "centered":
            return float(off)
        Vn, R = self.V_num, self.realization_num
        rolls = np.stack([np.roll(V_range, r) for r in range(R)])                   # (R, V_num), as roll_V_range
        z = np.linspace(-1, 1, 4003)[1:-1]
        pz = (1 - z ** 2) ** ((self.KQ_dim - 3) / 2)
        pz = pz / pz.sum()
        if getattr(self, "scale_z_env", False):
            z = z * np.sqrt(self.KQ_dim / getattr(self, "z_ref_dim", 30))
        d = (np.arange(Vn) - z[:, None] * Vn) % Vn                                  # bayes_likelihood.soft_roll's kernel
        d = np.minimum(d, Vn - d)
        P = np.exp(-d ** 2)
        P = P / P.sum(-1, keepdims=True)
        m = (P @ rolls.T).mean(-1)                                                  # mean over realizations of V(x; z)
        return -float((m * pz).sum())

