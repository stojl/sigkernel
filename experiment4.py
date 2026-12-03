import torch
import torch.distributions as tdist
import sigpde.torch as sig
import csv
import math
from independence_test import HSIC, dCov, dCovMod
from samplers import LinearSDE, Fourier, sampler, NonLinearSDE

def tensor_norm(x, C=2, alpha=1):
  return C - (C - 1) / (x.sqrt())**alpha

def add_time(x):
    return LinearSDE.add_time(x)

def time_norm(x, time=True):
    if time:
        x = LinearSDE.add_time(x)
    return x / x.pow(2).sum(dim=2).sqrt().max(dim=1).values.view(x.shape[0], 1, 1)

class SigHSIC():
    def __init__(self, x, y, linear=False):
        self.x = x
        self.y = y
        if linear:
            self.x_static = sig.kernels.LinearKernel()
            self.y_static = sig.kernels.LinearKernel()
        else:   
            self.x_dist = self.median_dist(self.x).cpu().item()
            self.y_dist = self.median_dist(self.y).cpu().item()
            self.x_static = sig.kernels.RBFKernel(self.x_dist)
            self.y_static = sig.kernels.RBFKernel(self.y_dist)
    
    def median_dist(self, x):
        x = x.view(-1, x.shape[2])
        
        x_norm = (x ** 2).sum(dim=1).unsqueeze(1)
        squared_dist_matrix = x_norm + x_norm.T - 2 * torch.mm(x, x.T)

        squared_dist_matrix = squared_dist_matrix.clamp(min=0)

        n = squared_dist_matrix.size(0)
        triu_indices = torch.triu_indices(n, n, offset=1, device=x.device)
        pairwise_squared_distances = squared_dist_matrix[triu_indices[0], triu_indices[1]]

        return pairwise_squared_distances.median()
    
    def test(self, m=1000, dyadic_order=0, sig_max_batch=1000, perm_max_batch=1000):
        self.sig_x = sig.RobustSigPDE(self.x_static, dyadic_order=dyadic_order)
        self.sig_y = sig.RobustSigPDE(self.y_static, dyadic_order=dyadic_order)
            
        KX = self.sig_x.gram(self.x, max_batch=sig_max_batch)
        KY = self.sig_y.gram(self.y, max_batch=sig_max_batch)
        
        self.HSIC = HSIC(KX, KY)
        return self.HSIC.test(alpha=0.05, perms=m, max_batch=perm_max_batch)
    
def set_all_seeds(x):
    torch.manual_seed(x)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(x)
        torch.cuda.manual_seed_all(x)
        
# GLOBAL PARAMS
device = torch.device('cuda:0')
dtype = torch.float64
perms = 500
n = 30
thin = 1
reps = 500
dyadic_order = 4

tests = {
    "SigLinear": lambda x, y : SigHSIC(add_time(x), add_time(y), linear=True).test(dyadic_order=dyadic_order),
    "SigRBF": lambda x, y : SigHSIC(add_time(x), add_time(y), linear=False).test(dyadic_order=dyadic_order)
}
                
ms = [0, 2, 4, 6, 8, 10]
p = 50
set_all_seeds(42)

simdist = tdist.Normal(torch.tensor([0], dtype=dtype, device=device), torch.tensor([1], dtype=dtype, device=device))
func = lambda x : x.pow(3)

print("HARMONICS")
with open("../speciale/rplots/robust_harmonics_test_3.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["test", "param", "run", "result"])
    
    for m in ms:
        print(f"m: {m}")
        new_sampler = sampler(simdist, simdist, func, p=p)
        torch.cuda.empty_cache()
        for i in range(reps):
            if i % 100 == 0:
                print(f"rep: {i}")
            X, Y = new_sampler.sample(n, m, thin=thin)
            
            for t_name, test in tests.items():
                p_value = test(X, Y) 
                writer.writerow([t_name, m, i, p_value])