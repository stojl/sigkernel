import torch
import torch.distributions as tdist
import sigkernel2
import csv
import math
from independence_test import HSIC, dCov, dCovMod
from samplers import LinearSDE, Fourier, sampler, NonLinearSDE

def tensor_norm(x, C=2, alpha=1):
  return C - (C - 1) / (x.sqrt())**alpha

class SigHSIC():
    def __init__(self, x, y, normalize=False, robust=False, alpha=0.5, linear=False):
        self.x = self.normalize(x) if normalize else x
        self.y = self.normalize(y) if normalize else y
        self.robust = robust
        self.normalizer = lambda x : tensor_norm(x, C=2, alpha=alpha)
        if linear:
            self.x_static = sigkernel2.LinearKernel()
            self.y_static = sigkernel2.LinearKernel()
        else:   
            self.x_dist = self.median_dist(self.x).cpu().item()
            self.y_dist = self.median_dist(self.y).cpu().item()
            self.x_static = sigkernel2.RBFKernel(self.x_dist)
            self.y_static = sigkernel2.RBFKernel(self.y_dist)
        
    def normalize(self, x):
        return x / x.abs().max(dim=1).values.unsqueeze(1)
    
    def median_dist(self, x):
        x = x.view(-1, x.shape[2])
        
        x_norm = (x ** 2).sum(dim=1).unsqueeze(1)
        squared_dist_matrix = x_norm + x_norm.T - 2 * torch.mm(x, x.T)

        squared_dist_matrix = squared_dist_matrix.clamp(min=0)

        n = squared_dist_matrix.size(0)
        triu_indices = torch.triu_indices(n, n, offset=1, device=x.device)
        pairwise_squared_distances = squared_dist_matrix[triu_indices[0], triu_indices[1]]

        return pairwise_squared_distances.median()
       
    def gram(self, x, dyadic_order=0, normalize=True):
        x = self.normalize(x) if normalize else x
        
        x_dist = self.median_dist(x).cpu().item()
        x_static = sigkernel2.RBFKernel(x_dist)
        if self.robust:
            sig_x = sigkernel2.RobustSigKernel(x_static, dyadic_order=dyadic_order, normalizer=self.normalizer)
        else:
            sig_x = sigkernel2.SigKernel2(x_static, dyadic_order=dyadic_order)
        
        return sig_x.gram(x)
    
    def test(self, m=1000, dyadic_order=0, sig_max_batch=100, perm_max_batch=1000):
        if self.robust:
            self.sig_x = sigkernel2.RobustSigKernel(self.x_static, dyadic_order=dyadic_order, normalizer=self.normalizer)
            self.sig_y = sigkernel2.RobustSigKernel(self.y_static, dyadic_order=dyadic_order, normalizer=self.normalizer)
        else:
            self.sig_x = sigkernel2.SigKernel2(self.x_static, dyadic_order=dyadic_order)
            self.sig_y = sigkernel2.SigKernel2(self.y_static, dyadic_order=dyadic_order)
            
        KX = self.sig_x.gram(self.x, max_batch=sig_max_batch)
        KY = self.sig_y.gram(self.y, max_batch=sig_max_batch)
        
        self.HSIC = HSIC(KX, KY)
        return self.HSIC.test(alpha=0.05, perms=m, max_batch=perm_max_batch)
    
class RBFHSIC():
    def __init__(self, x, y):
        self.x = x.view(x.shape[0], -1)
        self.y = y.view(y.shape[0], -1)
        
        self.x_dist = self.median_dist(self.x)
        self.y_dist = self.median_dist(self.y)
        
    def test(self, m=1000, perm_max_batch=1000):
        KX = self.rbf_kernel(self.x, self.x_dist)
        KY = self.rbf_kernel(self.y, self.y_dist)
        self.HSIC = HSIC(KX, KY)
        return self.HSIC.test(alpha=0.05, perms=m, max_batch=perm_max_batch)
    
    def median_dist(self, x):
        x_norm = (x ** 2).sum(dim=1).unsqueeze(1)
        squared_dist_matrix = x_norm + x_norm.T - 2 * torch.mm(x, x.T)

        squared_dist_matrix = squared_dist_matrix.clamp(min=0)

        n = squared_dist_matrix.size(0)
        triu_indices = torch.triu_indices(n, n, offset=1, device=x.device)
        pairwise_squared_distances = squared_dist_matrix[triu_indices[0], triu_indices[1]]

        return pairwise_squared_distances.median()
    
    def rbf_kernel(self, x, sigma):
        x_norm = (x**2).sum(dim=1).unsqueeze(1)  # Shape (batch_size, 1)
        squared_distances = x_norm + x_norm.T - 2 * torch.mm(x, x.T)
        kernel = torch.exp(-squared_distances / sigma)
        return kernel
    
def set_all_seeds(x):
    torch.manual_seed(x)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(x)
        torch.cuda.manual_seed_all(x)
        
# GLOBAL PARAMS
device = torch.device('cuda:0')
dtype = torch.float64
perms = 1000
n = 30
thin = 1
reps = 1000
dyadic_order = 3

tests = {
    "dCovHD": lambda x, y : dCovMod(x, y).test(),
    "dCov": lambda x, y : dCov(x, y).test(),
    "SigRBF": lambda x, y : SigHSIC(x, y).test(dyadic_order=dyadic_order),
    "SigRBFAddT": lambda x, y : SigHSIC(LinearSDE.add_time(x), LinearSDE.add_time(y)).test(dyadic_order=dyadic_order),
    "SigLinear": lambda x, y : SigHSIC(x, y, linear=True).test(dyadic_order=dyadic_order),
    "SigLinearAddT": lambda x, y : SigHSIC(LinearSDE.add_time(x), LinearSDE.add_time(y), linear=True).test(dyadic_order=dyadic_order),
    "RobustSigRBF": lambda x, y : SigHSIC(LinearSDE.add_time(x), LinearSDE.add_time(y), robust=True).test(dyadic_order=dyadic_order),
    "RobustSigLinear": lambda x, y : SigHSIC(LinearSDE.add_time(x), LinearSDE.add_time(y), robust=True, linear=True).test(dyadic_order=dyadic_order),
    "RBF": lambda x, y : RBFHSIC(x, y).test()
}

# FOURIER BASIS
alfas = [0, 0.25, 0.5, 0.75, 1.0]

set_all_seeds(42)
print("FOURIER BASIS")
with open("../speciale/rplots/robust_fourier_basis.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["test", "alfa", "run", "result"])
    
    for alf in alfas:
        print(f"rho: {alf}")
        torch.cuda.empty_cache()
        for i in range(reps):
            if i % 100 == 0:
                print(f"rep: {i}")
            X, Y = Fourier.sample(n, rho=alf, T=0.5, thin=thin)
            for t_name, test in tests.items():
                p_value = test(X, Y) 
                writer.writerow([t_name, alf, i, p_value])
                    
                    
# LINEAR SDE DRIFT
rho = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]

set_all_seeds(42)
print("LINEAR SDE DRIFT")
with open("../speciale/rplots/robust_linear_drift.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["test", "rho", "run", "result"])
    
    for r in rho:
        print(f"rho: {r}")
        torch.cuda.empty_cache()
        for i in range(reps):
            if i % 200 == 0:
                print(f"rep: {i}")
            X, Y = LinearSDE.sample(n=n, rho=r, thin=thin)
            for t_name, test in tests.items():
                p_value = test(X, Y) 
                writer.writerow([t_name, r, i, p_value])
                
# LINEAR SDE DIFFUSION

rho = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]

set_all_seeds(42)
print("LINEAR SDE DIFFUSION")
with open("../speciale/rplots/robust_linear_diffusion.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["test", "rho", "run", "result"])
    
    for r in rho:
        print(f"rho: {r}")
        torch.cuda.empty_cache()
        for i in range(reps):
            if i % 200 == 0:
                print(f"rep: {i}")
            X, Y = LinearSDE.sample_sig(n=n, rho=r, thin=thin)
            for t_name, test in tests.items():
                p_value = test(X, Y) 
                writer.writerow([t_name, r, i, p_value])
                    
# NON-LINEAR SDE
thetas = [0, 1.0, 2.0, 3.0, 4.0]

set_all_seeds(42)

print("NONLINEAR")
with open("../speciale/rplots/robust_nonlinear.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["test", "theta", "run", "result"])
    
    for theta in thetas:
        print(f"theta: {theta}")
        torch.cuda.empty_cache()
        for i in range(reps):
            if i % 200 == 0:
                print(f"rep: {i}")
            X, Y = NonLinearSDE.sample(n=n, theta=theta, dt=0.005, thin=1, device=device, dtype=dtype)
            for t_name, test in tests.items():
                p_value = test(X, Y) 
                writer.writerow([t_name, theta, i, p_value])
                
# HARMONICS
ms = [0, 2, 4, 6, 8, 10]
p = 50
set_all_seeds(42)

simdist = tdist.Normal(torch.tensor([0], dtype=dtype, device=device), torch.tensor([1], dtype=dtype, device=device))
func = lambda x : x.pow(3)

print("HARMONICS")
with open("../speciale/rplots/robust_harmonics.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["test", "m", "run", "result"])
    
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