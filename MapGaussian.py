import numpy as np

class MapGaussian:
    def __init__(self, mean=0, std=1):
        self.mean = mean
        self.std = std

    def map_gaussian(data):
        N = len(data)
        best_tau = None
        best_score = -np.inf
        scores = []

        cumsum = np.cumsum(data)
        cumsum2 = np.cumsum(data ** 2)
        eps = 1e-6
        for tau in range(5, N-5):
            n0 = tau
            n1 = N - tau
            
            if n0 < 2 or n1 < 2:
                continue
            
            sum0 = cumsum[tau-1]
            sumsq0 = cumsum2[tau-1]
            mu0 = sum0 /n0
            var0 = (sumsq0 - sum0 ** 2 / n0) / (n0 - 1) + eps

            sum1 = cumsum[-1] -sum0
            sumsq1 = cumsum2[-1] -sumsq0

            mu1 = sum1 / n1
            var1 = (sumsq1 - sum1 ** 2 / n1) / (n1 - 1) + eps

            loglike = -0.5 * (np.log(var0) + (data[:tau] - mu0) ** 2 / var0).sum()
            loglike += -0.5 * (np.log(var1) + (data[tau:] - mu1) ** 2 / var1).sum()

            scores.append(loglike)
            
            if loglike > best_score:
                best_score = loglike
                best_tau = tau

        return best_tau, scores