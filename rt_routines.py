# Routines that we use to caculate various ad-hoc things and we want to reuse them
# and not to show them all the time in the jypyter notebooks

import numpy as np 
import matplotlib.pyplot as plt 

def formal_solution_1st_order(tau, S, boundary):
    
    # For given boundary and given S grid and tau grid, solve the RT problem
    
    ND = len(S)
    
    I = np.zeros(ND)
    
    w_dd = np.zeros(ND)
    w_ddp = np.zeros(ND)
    
    I[ND-1] = boundary
    w_dd[ND-1] = 0.0
    w_ddp[ND-1] = 0.0
    
    for d in range(ND-2, -1, -1):
        
        delta = np.abs(tau[d+1] - tau[d]) # delta tau
        
        expdelta = np.exp(-delta)
        
        if delta < 5e-3:
            w_dd[d]  = delta * (1./2. - delta * (1./6. - delta * (1./24. - delta / 120.)))
            w_ddp[d] = delta * (1./2. - delta * (1./3. - delta * (1./8.  - delta / 30.)))
            expdelta = 1.0 - delta + delta*delta/2.0
        else:
            w_dd[d]  = 1.0 - 1.0/delta + expdelta/delta
            w_ddp[d] = -expdelta/delta - expdelta + 1.0/delta
        
        I[d] = I[d+1] * expdelta + w_ddp[d] * S[d+1] + w_dd[d] * S[d]
        
    return I

# main function to check if it all works out ok

def calc_lambda_monoc(tau):
    ND = tau.shape[0]
    lambda_monoc = np.zeros((ND,ND))

    for d in range(0,ND):
        S_mock = np.zeros(ND)
        S_mock[d] = 1.0
            
        lambda_monoc[:,d] = formal_solution_1st_order(tau,S_mock,0)

    return lambda_monoc

def calc_lambda_full(tau):
    
    # First we need integration in angle: 
    NM = 3
    mu, wm = np.polynomial.legendre.leggauss(NM)
    
    mu = (mu + 1.0) *0.5
    wm *= 0.5
    
    ND = len(tau)
    
    llambda_full = np.zeros([ND, ND])
    
    for m in range(0,NM):
        
        # Find positive: 
        lambda_temp = calc_lambda_monoc(tau/mu[m])
        
        llambda_full += lambda_temp * 0.5 * wm[m]
        
        lambda_temp = calc_lambda_monoc(tau[::-1]/mu[m])
        
        llambda_full += lambda_temp[::-1,::-1] * 0.5 * wm[m]
    
    #print (mu, wm)
    return llambda_full

ND = 101
log_tau = np.linspace(-5,5,ND)
tau = 10.0 ** log_tau
S = np.ones(len(tau))

# Check to different formal solutions:
#I_test = formal_solution_1st_order(tau, S, S[-1])
#print (I_test)

#I_test = formal_solution_1st_order(tau[::-1], S[::-1], 0)
#print (I_test)

lambda_test = calc_lambda_monoc(tau)

plt.figure(figsize=[10,5.5])
plt.imshow(np.log10(lambda_test), vmin=-7,vmax=0)
plt.tight_layout()
plt.colorbar()
plt.savefig('lambda_matrix_debug.png',bbox_inches='tight') # seems to be ok

# Next let's intergrate it along the directions so we get full lambda operator that 
# maps J -> S
lambda_test = calc_lambda_full(tau)

plt.figure(figsize=[10,5.5])
plt.imshow(np.log10(lambda_test), vmin=-7,vmax=0)
plt.tight_layout()
plt.colorbar()
plt.savefig('lambda_full_matrix_debug.png',bbox_inches='tight') # seems to be ok

