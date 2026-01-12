#!/usr/bin/env python
# 
# findsep.py
# 
# Hannah Aizenman, 2011-01-02
# 
# Final for Pattern Recognition  
#
"""Finds seperations in the data and determines if the points are in the manifold"""
                                                                                 
__docformat__ = "restructuredtext"  

# http://docs.python.org/library/multiprocessing.html
from multiprocessing import Pool, Queue
# http://docs.python.org/library/logging.html
import logging
# http://docs.python.org/library/random.html
import random
# http://docs.python.org/library/time.html
import time

# http://docs.scipy.org/doc/numpy-1.6.0/reference/                               
import numpy as np                                                               
# http://docs.scipy.org/doc/scipy/reference/tutorial/linalg.html
import scipy.linalg as la

import gendata 
import evalsep
import thresherror
import utils

log = logging.getLogger(utils.LOGNAME)

def FindSeparation(D, k, S, epsilon = 2**-53, debug=False, parallel=True):
        """Sucessively samples points to define a linear 
        manifold for a dimenension K and selects the manifold 
        closest to a number of points.        
        
        Parameters
        ----------
        D: array_like
            dataset
        k: int
            dimension in which the manifold lies
        S: int
            estimated lower bound on number of clusters 
            in the subspace
        epsilon: float, optional
            epsilon to use in calculations
        debug: bool, optional
            also return the array of distances used to 
            determine whether a manifold exists
        parallel: bool, optional
            use the parallel version of findsep
            
            
        Returns
        ----------
        eta: float
            goodness of seperation
        tau: float
            minumum error threshold of distances
        phi: array_like 
            point on manifold representing origin
        beta: array_like 
            basis of the manifold
        dist: array_like, optional
            distances between observations and the manifold
    
            
        See Also                                                                                            
        ----------
        find_single_sep: finds a single manifold   
        
        """
        eta, tau, phi, beta, dist = -1*np.inf, -1*np.inf, 0, np.array([0]), np.array([0]) 
        
        numrows = D.shape[0]
        
        if k+1 > numrows: #sample larger than pop
                log.error("D too small to take sample")
                return eta, tau, phi, beta
        
        N = int(min(np.log(epsilon)/np.log(1-(1.0/S)**k), numrows))
        
        if (not N and not numrows): #N is 0 and D is empty
                log.error("N is O and D is empty")
                return eta, tau, phi, beta 
        elif not N:
                log.warning("N is 0")
                N = numrows
                        
        allinds = range(numrows)
        
        # loop of findsep
        if parallel:
            results = parallel_trials(D, k, allinds, N)
        else:
            results = [find_single_sep(D, k, allinds) for i in range(N)]
            
        for G, T, O, B, distances in results:
            if G > eta:
                eta, tau, phi, beta = G, T, O, B
                dist = distances
                
        if debug:
                return eta, tau, phi, beta, dist
                
        return eta, tau, phi, beta
    
def parallel_trials(D, k, allinds, N, processes=None):
    """parallel version of FindSeperation
    
    Parameters
    ----------
    D: array_like
        dataset
    k: int
        dimensionality of manifold
    allinds: int
        array of indices in D
    N: int
        number of trials
    processes: int, optional
        number of process to spawn 
        None defaults to number of cores
    
    
    Returns
    ----------
    results: list of tuple 
        each tuple contains (G, T, O, B, distances)
    
        
    See Also
    ----------
    find_single_sep: finds a single manifold
    
    """
    log.info("Setting up pool for multiprocessing")
    pool = Pool(processes=processes)                                                                                 
    args = [(D, k, allinds) for i in range(N)]                                                    
    log.info("starting {} trials: {}".format(N, time.clock())),                                       
    results = pool.map(parallel_single_sep, args)                                                     
    pool.close()                                                                                  
    pool.join()                                                                                   
    log.info("finished {} trials: {}".format(N, time.clock())) 
    return results


def parallel_single_sep(args):
    """wrapper for find_single_sep that unpacks args
    
    Parameters
    ----------
    args: tuple
        arguments to be passed into find_single_sep
        
        
    See Also
    ----------
    find_single_sep: finds a single manifold 
    
    """
    return find_single_sep(*args)


def find_single_sep(D, k, allinds):
    """Finds a single manifold. 
    
    Parameters
    ----------
    D: array_like                                                                                            
        Dataset                                                                                         
    k: int                                                                                            
        dimensionality of manifold                                                                      
    allinds: array_like                                                                                      
        indices in D                                                                           
    
        
    Returns
    ----------
    G: float
        goodness of seperation                                                            
    T: float
        minumum error threshold of distances                                              
    O: array_like
       point on manifold representing origin                                             
    B: array_like
       basis of the manifold  
    distances: array_like
       distances between observations and the manifold                          
    
       
    See Also
    ----------
    approx_plane: generates a random manifold
    lmclus.evalsep.evalgoodness: evaluates the separateness of the manifold
    
    """
    B, O, samp_inds = approx_plane(D, k, allinds)
    xprime = D[np.setdiff1d(allinds, samp_inds)]-O
                             
    if not xprime.any(): #xprime is empty, so there's nothing to cluster
        log.error("No points to cluster")
        return  -1*np.inf, -1*np.inf, B, O, []
    #vectorized form
    distances = ((xprime.T)**2).sum(0)**2 - (np.dot(B.T, xprime.T)**2).sum(0)**2
    G, T = evalsep.evalgoodness(distances)
    return G, T, O, B, distances
    

def approx_plane(D, k, allinds):
    """Generates a random manifold.
    
    Parameters
    ----------
    D: array_like                                                                                        
        Dataset                                                                                        
    k: int                                                                                           
        dimensionality of manifold                                                                     
    allinds: array_like                                                                                  
        indices in D 
   
        
    Returns
    ----------
    O: array_like 
        point on manifold representing origin                                                        
    B: array_like
        basis of the manifold
    samp_inds: list
        indices of points in D used to generate the manifold
    
    """
    # returns a list of random indices                                                                       
    samp_inds = random.sample(allinds, k+1)                                                           
    M = D[samp_inds]                                                                                         
    O = M[np.random.randint(k+1)]                                                                            
    #uses svd to calculate the basis                                                                         
    #expects a d*k matrix, d=dimensionality
    B = la.orth((M-O).T)
    return B, O, samp_inds
        
def test_approx():
    D = np.array([[1,1,1],[1,3,1],[0,1,1]])
    B, O, samp_inds = approx_plane(D,2, range(D.shape[0]))
    np.testing.assert_almost_equal(np.abs(B[0,0]), np.abs(B[1,1]))
    np.testing.assert_almost_equal(np.abs(B[0,1]), np.abs(B[1,0]))
    np.testing.assert_almost_equal(B[2], np.array([0.,0.]))
    return

def test_1plane():
    D = gendata.sim3clust(False, n=1, sigma=2**-53)
    B, O, samp_inds = approx_plane(D, 2, range(D.shape[0])) 
    np.testing.assert_almost_equal(np.abs(B[0,0]), np.abs(B[1,1]))                                               
    np.testing.assert_almost_equal(np.abs(B[0,1]), np.abs(B[1,0]))                                               
    np.testing.assert_almost_equal(B[2], np.array([0.,0.])) 
    return
                
def test_find3c():
    D = gendata.sim3clust(False, n=3, sigma=.25)
    plotname = "fsep3clus"
    eta, tau, phi, beta, dist = FindSeparation(D, 2, 2, debug=True)
    np.testing.assert_equal(tau, thresherror.plotJ(dist, plotname))         
    print "Graph of test is {}.png".format(plotname)
    return

def test_find2c():
    D = gendata.sim3clust(False, n=2, sigma=.25)                                                                                                                                                           
    eta, tau, phi, beta, dist = FindSeparation(D, 2, 2, debug=True)                      
    plotname = "fsep2clus"
    np.testing.assert_equal(tau, thresherror.plotJ(dist, plotname))
    print "Graph of test is {}.png".format(plotname)        
    
def test_find1k():
    D = gendata.sim3clust(False, n=2)
    eta, tau, phi, beta, dist = FindSeparation(D, 1, 2, debug=True)
    plotname = "fsep1manifold"
    np.testing.assert_equal(tau, thresherror.plotJ(dist, plotname))
    print "Graph of test is {}.png".format(plotname)
    
    
if __name__ == "__main__":
    log = utils.setup_logging(".", loglevel=logging.INFO)
    test_approx()
    test_1plane()
    test_find3c()
    test_find2c()
    test_find1k()
