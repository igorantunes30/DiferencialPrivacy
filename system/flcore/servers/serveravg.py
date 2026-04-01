# PFLlib: Personalized Federated Learning Algorithm Library
# Copyright (C) 2021  Jianqing Zhang

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License along
# with this program; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

import time
import os
import h5py
import numpy as np
import torch
from flcore.clients.clientavg import clientAVG
from flcore.servers.serverbase import Server
from threading import Thread


class FedAvg(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        # select slow clients
        self.set_slow_clients()
        self.set_clients(clientAVG)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        # self.load_model()
        self.Budget = []
        self.rs_epsilon = []
        self.privacy = args.privacy
        self.dp_sigma = args.dp_sigma

    def train(self):
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.current_round = i  # Update current round for TensorBoard
            self.selected_clients = self.select_clients()
            self.send_models()

            if i%self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate global model")
                self.evaluate()

            for client in self.selected_clients:
                client.train()

            # threads = [Thread(target=client.train)
            #            for client in self.selected_clients]
            # [t.start() for t in threads]
            # [t.join() for t in threads]

            # Coleta acurácia por época local (média entre clientes selecionados)
            epoch_accs_per_client = [
                c.per_epoch_train_acc for c in self.selected_clients
                if hasattr(c, 'per_epoch_train_acc') and c.per_epoch_train_acc
            ]
            if epoch_accs_per_client:
                n_epochs = len(epoch_accs_per_client[0])
                avg_epoch_acc = [
                    float(np.mean([client_eps[e] for client_eps in epoch_accs_per_client]))
                    for e in range(n_epochs)
                ]
            else:
                avg_epoch_acc = []

            if not hasattr(self, 'rs_per_round_epochs'):
                self.rs_per_round_epochs = {}
            self.rs_per_round_epochs[i] = avg_epoch_acc

            if self.privacy:
                epsilons = [c.current_epsilon for c in self.selected_clients]
                avg_epsilon = sum(epsilons) / len(epsilons) if epsilons else 0
                self.rs_epsilon.append(avg_epsilon)
                print(f"Round {i} - Average Epsilon: {avg_epsilon:.4f}")
                # TensorBoard logging for privacy
                if self.tensorboard:
                    self.tb_logger.log_privacy_metrics(i, avg_epsilon)

            self.write_progress(i)

            self.receive_models()
            if self.dlg_eval and i%self.dlg_gap == 0:
                self.call_dlg(i)
            self.aggregate_parameters()

            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])

            # TensorBoard logging for time and clients
            if self.tensorboard:
                self.tb_logger.log_time_cost(i, self.Budget[-1])
                self.tb_logger.log_client_participation(i, len(self.selected_clients), len(self.uploaded_ids))
                # Log GPU memory if available
                if self.device == 'cuda' and torch.cuda.is_available():
                    gpu_mem = torch.cuda.memory_allocated() / (1024 ** 2)  # Convert to MB
                    self.tb_logger.log_memory_usage(i, gpu_memory_mb=gpu_mem)

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        # self.print_(max(self.rs_test_acc), max(
        #     self.rs_train_acc), min(self.rs_train_loss))
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))

        self.save_results()
        self.save_global_model()

        if self.privacy and len(self.rs_epsilon) > 0:
            self.save_epsilon_results()

        if self.num_new_clients > 0:
            self.eval_new_clients = True
            self.set_new_clients(clientAVG)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()

        # Close TensorBoard logger
        if self.tensorboard:
            self.tb_logger.close()

    def save_epsilon_results(self):
        result_path = "../results/"
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        algo = f"{self.dataset}_{self.algorithm}_sigma{self.dp_sigma}_{self.goal}_{self.times}"
        file_path = result_path + f"{algo}_epsilon.h5"
        print(f"Saving epsilon results to: {file_path}")

        with h5py.File(file_path, 'w') as hf:
            hf.create_dataset('rs_epsilon', data=self.rs_epsilon)
            hf.create_dataset('dp_sigma', data=self.dp_sigma)
            hf.create_dataset('rounds', data=list(range(len(self.rs_epsilon))))
