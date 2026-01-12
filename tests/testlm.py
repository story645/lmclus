#!/usr/bin/env python2.7                                                                            
#                                                                                                
# testlm.py                                                                                      
#                                                                                                
# Hannah Aizenman, 2012-01-4                                                                               
#                                                                                                
# Tests for final project
                                
"""Generates a sample dataset"""
                                
__docformat__ = "restructuredtext"

# http://docs.python.org/library/os.html
import os
# http://docs.python.org/library/logging.html
import logging

# http://docs.scipy.org/doc/numpy-1.6.0/reference/  
import numpy as np       
# http://nedbatchelder.com/code/coverage/api.html
from coverage import coverage

import matplotlib
import matplotlib.pyplot as plt

from lmclus import utils
from lmclus import thresherror
from lmclus import findmaxima
from lmclus import evalsep
from lmclus import findsep
from lmclus import gendata
from lmclus import lmclus

def test_J():
	thresherror.testJ_dmonogap()
	thresherror.testJ_dfar()
	thresherror.testJ_dclose()
	thresherror.testJ_dnothresh()
	return
	
def test_maxima():
	findmaxima.test_localmax()
	findmaxima.test_nocorner()
	findmaxima.test_plateau()
	return
	
def test_evalsep():
	evalsep.test_criterion_depth()
	evalsep.test_discriminability()
	evalsep.test_evalgoodness()   
	return
	
def test_gendata():
	gendata.test_LMmodel()
	gendata.sim3clust(True)
		
def test_findsep():
	findsep.test_approx()
	findsep.test_1plane()
	findsep.test_find3c()
	findsep.test_find2c()
	findsep.test_find1k()
	return

def test_lmclus():
	lmclus.test_findclus()
	lmclus.test_updateD()
	lmclus.test_LMCLUS_serial()
	lmclus.test_LMCLUS_parallel()                                                                        
							
def test_all():
	test_J()
	test_maxima()
	test_evalsep()
	test_gendata()
	test_findsep()
	test_lmclus()
	return
	
if __name__ == '__main__':
	cov = coverage(branch=True)
	cov.start()                                                                          
	cov.exclude("import")                                                            
	cov.exclude(r'^\"{3}[\W\w]*"{3}$')                                           
	cov.exclude("__docformat__ = \"restructuredtext\"")
	log = utils.setup_logging(".", loglevel=logging.INFO)
	utils.new_dir(os.path.join(os.getcwd(), "tests"))
	test_all()
	cov.stop()                               
	cov.html_report(directory='covhtml') 
