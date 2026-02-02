import copy

class EarlyStopping:
    def __init__(self, patience=20, delta=0.0):
        """
        参数：
        - patience: 容忍多少个 epoch 无提升
        - delta: 最小提升幅度（小于此视为无提升）
        """
        self.patience = patience
        self.delta = delta
        self.best_acc = 0.0
        self.counter = 0
        self.early_stop = False
        self.best_model_wts = None

    def step(self, acc, model):
        if acc > self.best_acc + self.delta:
            self.best_acc = acc
            self.best_model_wts = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
