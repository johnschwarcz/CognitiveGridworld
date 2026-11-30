import os; import torch; import numpy as np; import pylab as plt; from tqdm import tqdm;
from sklearn.decomposition import PCA; from sklearn.linear_model import LogisticRegression
from main.utils import tnp; from main.env.env_control_manager import Env_control_manager
from main.model.model_architecture import Model_architecture as Model

def _scalar(x):
    """a logged loss / gradient norm (float, or 0-d / 1-element numpy array or torch tensor) as a Python number: NumPy >= 2.4
    no longer stores a 1-element array in a scalar slot (all four start as torch.zeros(1); outside SANITY the gradient
    norms stay so, and generator_loss without learned embeddings)"""
    return x.item() if hasattr(x, "item") else float(x)

class Env_model_data_manager(Env_control_manager):

    def prep_data_manager(self):
        self.test_e = 0
        self.hid_dim_or_1k = min(1000, self.hid_dim)
        test_episodes = 2 + (self.episodes // self.checkpoint_every if self.training else self.episodes)   # training=False: all tests
        self.test_model_update_dim, self.test_model_input_dim = [np.zeros((test_episodes, self.hid_dim_or_1k)) for _ in range(2)]
        self.classifier_loss_log, self.generator_loss_log, self.test_SII_score, self.test_SII_coef, self.readin_grad_log, self.readout_grad_log, \
                                                                                                       = [np.zeros(test_episodes) for _ in range(6)]
        self.test_SII_r = np.full(test_episodes, np.nan)    # Pearson r of FR_T and correctness at T (since 11-10-2026)
        self.test_net_joint_DKL, self.test_net_naive_DKL, self.test_accs, self.train_accs, self.test_TPs, self.train_TPs, self.test_mses, self.train_mses \
                                                                                            = [np.zeros((test_episodes, self.step_num)) for _ in range(8)]

    def run_external_logger(self):
        if self.external_logger is None: return
        for k, v in self.external_logger(self).items():
            self.custom_log.setdefault(k, []).append(v)

    def log_model(self):
        if self.test_set:
            self.test_accs[self.test_e, :] = self.model_acc.mean(0)
            self.test_TPs[self.test_e, :] = self.model_TP.mean(0)
            self.test_mses[self.test_e, :] = self.model_mse.mean(0)
            if self.training and (self.mode == "SANITY") and (self.skip_training_analyses is False):
                self.perform_sanity_training_analyses()
            self.test_e += 1
        elif getattr(self, "defer_train_outputs", False):
            self._train_log_due = self.test_e           # written by flush_train_log, from the block's last training iteration
        else:
            # Overwrites until test
            self.classifier_loss_log[self.test_e] = _scalar(self.classifier_loss)
            self.generator_loss_log[self.test_e] = _scalar(self.generator_loss)
            self.readout_grad_log[self.test_e] = _scalar(self.readout_grad)
            self.readin_grad_log[self.test_e] = _scalar(self.readin_grad)
            self.train_accs[self.test_e, :] = self.model_acc.mean(0)
            self.train_TPs[self.test_e, :] = self.model_TP.mean(0)
            self.train_mses[self.test_e, :] = self.model_mse.mean(0)
        
    def flush_train_log(self):
        """defer_train_outputs: write the training slots log_model skipped, from the latest training iteration's outputs (the
        values the overwrites would have left). Called before each test episode, after the episode loop and by save()."""
        e = self.__dict__.pop("_train_log_due", None)
        if e is None:
            return
        self.classifier_loss_log[e] = _scalar(self.classifier_loss)
        self.generator_loss_log[e] = _scalar(self.generator_loss)
        self.readout_grad_log[e] = _scalar(self.readout_grad)
        self.readin_grad_log[e] = _scalar(self.readin_grad)
        self.train_accs[e, :] = self.model_acc.mean(0)
        self.train_TPs[e, :] = self.model_TP.mean(0)
        self.train_mses[e, :] = self.model_mse.mean(0)

    def perform_sanity_training_analyses(self):
            self.test_net_joint_DKL[self.test_e, :] = self.DKL(self.model_goal_belief, self.joint_goal_belief)
            self.test_net_naive_DKL[self.test_e, :] = self.DKL(self.model_goal_belief, self.naive_goal_belief)
            X = self.SII[:, -1].reshape(-1, 1)            # Factorization Regret at T: KL(Joint || Naive), forward (symmetric + clipped in logs made before 11-10-2026)
            Y = self.model_acc[:, -1]

            if len(np.unique(Y)) > 1:
                reg = LogisticRegression().fit(X, Y) # predict final step acc from final step SII
                self.test_SII_score[self.test_e] = reg.score(X, Y)
                self.test_SII_coef[self.test_e] = reg.coef_[0][0]
            else:                                         # all wrong or all right: no fit (sklearn needs two classes)
                self.test_SII_score[self.test_e] = self.test_SII_coef[self.test_e] = np.nan
            x, y = np.asarray(X, np.float64).ravel(), np.asarray(Y, np.float64).ravel()   # the correlation the figures plot
            self.test_SII_r[self.test_e] = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan

            if self.hid_dim < 10000:
                try:
                    # Get total dimensionality of LSTM input and output 
                    update_pca = PCA(n_components = self.hid_dim_or_1k).fit(self.model_update_flat.reshape(-1, self.hid_dim))
                    input_pca = PCA(n_components = self.hid_dim_or_1k).fit(self.model_input_flat.reshape(-1, self.hid_dim))
                    self.test_model_update_dim[self.test_e] = update_pca.explained_variance_
                    self.test_model_input_dim[self.test_e] = input_pca.explained_variance_
                except:
                    self.test_model_update_dim[self.test_e] = np.nan
                    self.test_model_input_dim[self.test_e] = np.nan


    def save(self):
        self.flush_train_log()
        save_path = self.DATA_path + self.save_env + "_net.pth"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        save_dict = {                         
                "readin_grad_log_through_training": self.readin_grad_log[:self.test_e],
                "readout_grad_log_through_training": self.readout_grad_log[:self.test_e],
                "test_model_input_dim_through_training": self.test_model_input_dim[:self.test_e], 
                "test_model_update_dim_through_training": self.test_model_update_dim[:self.test_e], 
                "test_net_joint_DKL_through_training": self.test_net_joint_DKL[:self.test_e], 
                "test_net_naive_DKL_through_training": self.test_net_naive_DKL[:self.test_e], 
                "test_SII_score_through_training": self.test_SII_score[:self.test_e],
                "test_SII_coef_through_training": self.test_SII_coef[:self.test_e],
                "test_SII_r_through_training": self.test_SII_r[:self.test_e],
                "test_acc_through_training":  self.test_accs[:self.test_e], 
                "train_acc_through_training": self.train_accs[:self.test_e], 
                "gen_loss_through_training":  self.generator_loss_log[:self.test_e], 
                "pol_loss_through_training":  self.classifier_loss_log[:self.test_e], 

                "K": self.all_K, "Q": self.all_Q,
                "model_K": tnp(self.model.all_K,'np'), 
                "model_Q": tnp(self.model.all_Q,'np'),
                "weights": self.model.state_dict()}
        try:
            torch.save(save_dict, save_path)
            print("ENV SAVED")
        except:
            print("SAVING FAILED")
            torch.save(save_dict, save_path)

    def load(self):
        # load_dict = torch.load(self.DATA_path + self.load_env + "_net.pth", weights_only=False)
        load_dict = torch.load(self.DATA_path + self.load_env + "_net.pth", weights_only=False, map_location="cpu")   # no file: raises here
        try:
            self.all_K = load_dict["K"]
            self.all_Q = load_dict["Q"]
            self.model.load_state_dict(load_dict["weights"])
            with torch.no_grad():       # in place: the optimizers hold these tensors (new Parameters would never train)
                self.model.all_K.copy_(tnp(load_dict["model_K"], 'torch', self.device))
                self.model.all_Q.copy_(tnp(load_dict["model_Q"], 'torch', self.device))

            self.readin_grad_log_through_training = self.skippable_load(load_dict, "readin_grad_log_through_training")
            self.readout_grad_log_through_training = self.skippable_load(load_dict, "readout_grad_log_through_training")
            self.test_model_input_dim_through_training = self.skippable_load(load_dict, "test_model_input_dim_through_training")
            self.test_model_update_dim_through_training = self.skippable_load(load_dict, "test_model_update_dim_through_training")
            self.test_SII_coef_through_training = self.skippable_load(load_dict, "test_SII_coef_through_training")
            self.test_SII_score_through_training = self.skippable_load(load_dict, "test_SII_score_through_training")
            self.test_SII_r_through_training = self.skippable_load(load_dict, "test_SII_r_through_training")
            self.test_net_joint_DKL_through_training = self.skippable_load(load_dict, "test_net_joint_DKL_through_training")
            self.test_net_naive_DKL_through_training = self.skippable_load(load_dict, "test_net_naive_DKL_through_training")
            self.train_acc_through_training = self.skippable_load(load_dict, "train_acc_through_training")
            self.test_acc_through_training = self.skippable_load(load_dict, "test_acc_through_training")
            self.gen_loss_through_training = self.skippable_load(load_dict, "gen_loss_through_training")
            self.pol_loss_through_training = self.skippable_load(load_dict, "pol_loss_through_training")

            self.loaded = True      # checked by run_model for freeze_generator (the except branch below does not set it)
            print("ENV LOADED")
        except Exception as e:
            print(f"LOADING FAILED ({type(e).__name__}: {e}); loading the weights only")
            self.model.load_state_dict(load_dict["weights"])

    def skippable_load(self, load_dict, field):
        if field in load_dict:
            return load_dict[field]
        else:
            if self.load_warnings:
                print(f"{field} not found.")
            return None