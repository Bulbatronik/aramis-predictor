from ..architecture.VAE_keras import VAE
from ..dataset.preprocess import create_sequences
from ..model.evaluate import eval_model, select_best_threshold
from ..utils.metric.tools import precision_recall_f1
from ..utils.visualization.visualization_utils import plot_mse_hist
class Centralized:
    def __init__(self, PARAMS, train, valid, test, save_path_base):
        self.name = 'Centr'
        self.params = PARAMS
        self.vae_centr = VAE(self.params, name=self.name)
        self.train = train
        self.valid = valid
        self.test = test
        self.save_path_base = save_path_base
        
    def _train(self, x_train, save_path_base):
        self.vae_centr.vae.summary()
        self.vae_centr.compile(optimizer=self.params['optimizer'])
        self.vae_centr.fit(x_train, epochs=self.params['epochs'], 
                           batch_size=self.params['batch_size'], 
                           shuffle=True)
        self.vae_centr.save(self.save_path_base + self.name)
    
    def _validate(self):
        print("Selecting best threshold")
        normal_mse, abnormal_mse = eval_model(self.vae_centr, self.valid, self.params)
        best_threshold = select_best_threshold(normal_mse, abnormal_mse)
        print("Best threshold: ", best_threshold)
        return best_threshold
    
    def _evaluate(self, thr):
        normal_mse, abnormal_mse = eval_model(self.vae_centr, self.test)
        p, r, f1 = precision_recall_f1(normal_mse, abnormal_mse, thr)
        print(f"Precision: {p:.2f}, Recall: {r:.2f}, F1: {f1:.2f}")
        plot_mse_hist(normal_mse, abnormal_mse, thr, self.save_path_base + self.name)
        return p, r, f1
        
    
    def run(self, save_path_base):
        # prepare the data
        x_train = create_sequences(self.train, window=self.params['window'], 
                                   stride=self.params['stride'], 
                                   shuffle=True)
        # train the model
        self._train(x_train, save_path_base)
        # Select threshold *Validation*
        thr = self._validate()
        # Evaluate the model *Test*
        p, r, f1 = self._evaluate(thr)
        return p, r, f1
        