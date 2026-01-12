#!/usr/bin/env python
# 
# lmclus.py
# 
# Hannah Aizenman, 2011-01-05
# 
# Final for Pattern Recognition  
#
"""Calculates Linear Manifold Clustering """
                                                                    
__docformat__ = "restructuredtext"  

# http://docs.python.org/library/os.html
import os
# http://docs.python.org/library/logging.html
import logging

# http://docs.scipy.org/doc/numpy-1.6.0/reference/                  
import numpy as np                                                  
# http://docs.scipy.org/doc/scipy/reference/tutorial/linalg.html
import scipy.linalg as la
# http://matplotlib.sourceforge.net/      
import matplotlib                                          
# http://matplotlib.sourceforge.net/api/pyplot_api.html    
import matplotlib.pyplot as plt
# http://matplotlib.sourceforge.net/mpl_toolkits/mplot3d/index.html
from mpl_toolkits.mplot3d import Axes3D   

import findsep
import gendata
import utils

def LMCLUS(D, K, S, Gamma, debug=False, parallel=True):
        """ Keeps paritioning smaller subsets of the data
        until all the data is associated with some manifold. 
        
        Parameters
        ----------
        D: array_like
            dataset
        K: int
            maximum linear manifold dimension
        S: int
            sampling level (lower bound on number of clusters in the space)
        Gamma: float
            sensitivity threshold
        debug: bool, optional
            | True: output everything to standard out
            | False: output errors and warnings to standard out
        
        parallel: bool, optional
            use parallel findseparation
            
            
        Returns
        ----------
        C: dict of dict
            | contains dictionary of clusters
            | {cluster # : dictionary of cluster attributes}
            | (cluster # starts at i)
            | Dictionary of cluster attributes:
            |     {clusInds: indices in D of observations in cluster, 
            |      LmDim: manifold that revealed seperation, 
            |      eta: goodness of seperation,
            |      tau: minimum error threshold,
            |      phi: manifold origin,
            |      beta: manifold basis}
                
        labelmap: array_like
            codebook of integer labels for clusters in D
                
        See Also
        ----------
        lmclus.findsep.FindSeparation: 
            finds manifolds based on seperations in the data
            
        Notes
        ----------
        .. warning:: LmDim is off by one

        | source: 
        | Haralick, Robert and Harpaz, Rave. Linear manifold clustering in
        | high dimensional spaces by stochastic search.
        | Pattern Recognition (2007), vol. 40(10), pp 2672-2684.
        | http://acc6.its.brooklyn.cuny.edu/~rbharpaz/lmclusV3.pdf
        
        
        Examples
        ----------
        >>> from lmclus.lmclus import LMCLUS
        >>> from lmclus.gendata import sim3clust
        >>> D = sim3clust()
        >>> C, labelmap = LMCLUS(D, K=2, S=3, Gamma=5.0) #takes a while
        >>> C.keys()
        ['1', '0', '3', '2'] #random 
        >>> labelmap
        array([1, 0, 0, ..., 2, 2, 3], dtype=int16) #random
        """
        #setup logging: either logs everything or only warnings
        if debug:
                log = utils.setup_logging(".", loglevel=logging.INFO) 
        else:
                log = utils.setup_logging(".", loglevel=logging.WARNING)
                
        #note: passing arguments in keyword=value form to avoid errors with order
        #http://docs.python.org/tutorial/controlflow.html#more-on-defining-functions
        
        #fcargs contains all the arguments for find_cluster 
        i, C, fcargs = 0, dict(), dict()
        Dtotal = D.shape[0]
        DInds = range(Dtotal) # list of indices in the original dataset

        while DInds:
                # DpInds are the indices of the clusters in Dprime
                # clusInds are the indices of the clusters in the original dataset
                Dprime, clusInds, LmDim, DpInds = D, DInds, 0, range(D.shape[0])
                log.info("Init: Dprime={}, clusInds={}, LmDim={}, DpInds={}".format(
                           Dprime.shape, len(clusInds), LmDim, len(DpInds)))
        
                fcargs.update(dict(Dprime=Dprime, DpInds=DpInds, clusInds=clusInds))
                
                pleft = (Dtotal - (Dtotal-len(clusInds)))/(Dtotal*1.0)
                log.info("Trying to find clusters for {:.2%} of the points".format(pleft))

                for k in range(1, K+1): #python's range is [0,N)
                        log.info("Looking for {}-dimensional manifold".format(k))
                        log.info("looking at {} dim manifold for {:.2%} left".format(k, pleft))
                        while True:
                                eta, tau, phi, beta = findsep.FindSeparation(Dprime, k, S, parallel=parallel)
                                if eta<=Gamma: break    
                                fcargs.update(dict(beta=beta, tau=tau, phi=phi, k=k))
                                Dprime, DpInds, clusInds = find_clusters(**fcargs)
                                LmDim = k
                                
                log.info("Exited find sep loop: Dprime={}, eta={}".format(Dprime.shape, k, eta)) 
                C[str(i)] = dict(clusInds = clusInds, LmDim = LmDim, 
                                                 eta=eta, tau=tau, phi=phi, beta=beta) 
                log.info("Added cluster {}: LmDim={}".format(i, C[str(i)]['LmDim']))
                D, DInds = update_D(D=D, DInds=DInds, DpInds=DpInds, clusInds=clusInds)
                i+=1    
        
        return C, map_labels(C, Dtotal)
        
def find_clusters(Dprime, DpInds, clusInds, k, beta, tau, phi):
        """Finds a single linear manifold.
        
        Parameters
        ----------
        Dprime: array_like
            unclustered points
        DpInds: array_like
            indices in Dprime
        clusInds: array_like
            indices of unclustered points in the original dataset
        k: int
            dimensionality of the manifold
        tau: int 
            minimum error threshold                                            
        phi: array_like 
            manifold origin                                                    
        beta: array_like 
            manifold basis    
        
            
        Returns
        ----------
        Dprime: array_like
            points belonging to a single cluster
        DpInds: iterable 
            indices of those points in original Dprime
        clusInds: iterable 
            indices of the clustered points in the original dataset
        
            
        See Also
        ----------
        LMCLUS: Searches for manifolds in the dataset
        
        """
        distances = ((Dprime-phi).T**2).sum(0)**2 - (np.dot(beta.T, (Dprime-phi).T)**2).sum(0)**2
        DprimeNew = [(x, xi, ci) for (x, xi, ci, d) in 
                  zip(Dprime, DpInds,  clusInds, distances) if d < tau]
        Dprime = np.vstack((x[0] for x in DprimeNew))
        DpInds = [x[1] for x in DprimeNew] #index of cluster in D'
        clusInds = [x[2] for x in DprimeNew] #index of cluster in orig D
        return Dprime, DpInds, clusInds
    
        
def update_D(D, DInds, clusInds, DpInds):
        """Removes clustered points from D.
        
        Parameters
        ----------        
        D: array_like
            dataset
        DInds: iterable
            original indices in D
        clusInds: iterable
            indices of clusters in original D
        DpInds: iterable
            indices of clusters in Dprime
        
            
        Returns
        ----------        
        D: array_like
            unclustered points
        DInds: iterable 
            original indices of unclustered points
        
            
        See Also
        ----------
        LMCLUS: Searches for manifolds in the dataset
        
        """
        #maintains location of cluster in original data
        DInds = list(np.setdiff1d(DInds, clusInds))
        # D = D-D'
        D = D[np.setdiff1d(range(D.shape[0]), DpInds)] 
        return D, DInds

def map_labels(C, Dtotal):
        """Maps the cluster labels to the original data indices.
        
        Parameters
        ----------
        C: dict
            {cluster #: cluster attributes}
        Dtotal: int
            total # of points in the code book
        
            
        Returns
        ----------
        labelmap: iterable
            codebook containing labels for each index in original dataset
        
        See Also
        ----------
        LMCLUS: Searches for manifolds in the dataset
        
        """
        labelmap = np.empty((Dtotal), dtype=np.int16)
        for i in C: 
                labelmap[C[i]['clusInds']] = int(i)
        return labelmap 
        
    
def test_findclus():
        Dprime = gendata.sim3clust(plot=True, plotname="lmc_fc_gen")
        DpInds = clusInds = range(Dprime.shape[0])
        k = 2
        eta, tau, phi, beta = findsep.FindSeparation(Dprime, k, 3)         
        Dprime, DpInds, clusInds = find_clusters(Dprime, DpInds, clusInds, k, beta, tau, phi)
        np.testing.assert_array_equal(np.array(DpInds), np.array(clusInds))     
        
        #graph cluster      
        plotname = "lmc_findc"
        fig = plt.figure()                                                                          
        ax = fig.add_subplot(111, projection='3d')   
        ax.scatter(Dprime[:,0], Dprime[:,1], Dprime[:,2],  c='r')                                   
        fig.savefig(os.path.join("tests","{}.png".format(plotname))) 
        print "graph of test is {}.png".format(plotname)
        return

def test_updateD():
        D = gendata.sim3clust(plot=True, plotname="lmc_ud_gen")
        initD = D.shape[0]
        DpInds = clusInds = range(initD) 
        k = 2
        eta, tau, phi, beta = findsep.FindSeparation(D, k, 3) 
        Dprime, DpInds, clusInds = find_clusters(D, DpInds, clusInds, k, beta, tau, phi)  
        newDp = Dprime.shape[0]
        D, Dinds = update_D(D, DpInds, clusInds, DpInds)
        np.testing.assert_equal(D.shape[0], initD-newDp)
        
        #graph D and Dprime
        plotname = "lmc_testud"
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(Dprime[:,0], Dprime[:,1], Dprime[:,2], '.', c='r', label="Cluster")
        ax.plot(D[:,0], D[:,1], D[:,2], '.', c='b', label="Cluster")
        ax.set_title("Cluster=Red, Rest of Data=Blue")
        fig.savefig(os.path.join("tests","{}.png".format(plotname)))
        print "graph of test is {}.png".format(plotname)
        return
        
        
def LMCLUS_test(parallel=True):
        D = gendata.sim3clust(plot=True, plotname="lmclus_gen")
        C, labelmap = LMCLUS(D, K=2, S=3, Gamma=5.0, debug=True, parallel=parallel)
        
        # test that the label map didn't do something weird:
        np.testing.assert_equal(labelmap.min(), min([int(i) for i in C.keys()]))
        # check that there are at least 3 clusters, Ci starts at 0
        np.testing.assert_array_less(-1, (labelmap.max()-2))
        
        
        plotname = "lmc_testall"
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        for i in range(labelmap.max()+1):
           '.'     cluster = D[labelmap==i]
                ax.plot(cluster[:,0], cluster[:,1], cluster[:,2], '.', label="cluster {}".format(i))
        ax.legend(loc=3)
        fig.savefig(os.path.join("tests","{}.png".format(plotname)))                    
        "Graph of test is {}.png".format(plotname)                      
        return
    
def test_LMCLUS_parallel():
    LMCLUS_test()

def test_LMCLUS_serial():
    LMCLUS_test(False)    
    
if __name__ == "__main__":
        test_findclus()
        test_updateD()
        test_LMCLUS_serial()
        test_LMCLUS_parallel()