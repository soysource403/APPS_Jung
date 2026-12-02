#=============================================
# P bloom Functions written by python
# Do not use PANDAS: too slow
#=============================================
import numpy as np

# Probability of Blooming
def P_blooming(T,alpha,H50):
    GDD     = np.cumsum(np.maximum(0,T-(5.0)))
    P_bloom = 1/(1 + np.exp(-alpha*(GDD - (H50))))
    return P_bloom

# Probability of Blooming including other parameters
def P_blooming_A(T,A,alpha,H50,b):
    GDD     = np.cumsum(np.maximum(0,T-(5.0)))
    P_bloom = 1/(1 + np.exp(-alpha*(GDD - (H50 + b*A))))
    return P_bloom

def P_blooming_AA(T,A,A2,alpha,H50,b,b2):
    GDD     = np.cumsum(np.maximum(0,T-(5.0)))
    P_bloom = 1/(1 + np.exp(-alpha*(GDD - (H50 + b*A + b2*A2))))
    return P_bloom

def P_blooming_AAA(T,A,A2,A3,alpha,H50,b,b2,b3):
    GDD     = np.cumsum(np.maximum(0,T-(5.0)))
    P_bloom = 1/(1 + np.exp(-alpha*(GDD - (H50 + b*A + b2*A2 + b3*A3))))
    return P_bloom

def P_blooming_AAAA(T,A,A2,A3,A4,alpha,H50,b,b2,b3,b4):
    GDD     = np.cumsum(np.maximum(0,T-(5.0)))
    P_bloom = 1/(1 + np.exp(-alpha*(GDD - (H50 + b*A + b2*A2 + b3*A3 + b4*A4))))
    return P_bloom

# Producing 10% probability from the model 
def prob10(P_bloom, dates):
    idx = np.argmax(P_bloom >= 0.1)

    if P_bloom[idx] < 0.1:
        return None, None

    return dates[idx], P_bloom[idx]

# Producing 80% probability from the model 
def prob80(P_bloom, dates):
    idx = np.argmax(P_bloom >= 0.8)

    if P_bloom[idx] < 0.8:
        return None, None

    return dates[idx], P_bloom[idx]