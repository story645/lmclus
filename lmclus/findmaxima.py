#!/usr/bin/env python
# 
# findmaxima.py
# 
# Hannah Aizenman, 2011-01-02
# 
# Final for Pattern Recognition  
#
# Note: design sketched out by Michael Grossberg

"""Finds all local maxima in a list"""
                                                                                                           
__docformat__ = "restructuredtext"  

# http://docs.scipy.org/doc/numpy-1.6.0/reference/                                                         
import numpy as np 

def list_of_local_max(x):
	"""Finds all the local maxima in x
	
	Parameters
	----------	
  	x: iterable object of ints or floats
	   list containing local maxima


	Returns
	----------
	localmax: list 
	    list of local maxima
	indmax: list 
	    indices in x of local maxima
	
		
	"""
	localmax, indmax = [], []
	#catches left bound
	if x[0]>x[1]:
		localmax.append(x[0])
		indmax.append(0)
	i=1
	while i<(len(x)-1):
		#look for ascending
		if x[i]>x[i-1]:
			li = i # left corner
			#skips over right neighbor
			while((x[i]==x[i+1]) and i<(len(x)-2)):
				i+=1
			#set descending corner
			if x[i]>=x[i+1]:
				if i != li:
					localmax.append(x[li])
					indmax.append(li)
				localmax.append(x[i])
				indmax.append(i)
		i+=1
		
	#catches right bound		
	if x[-1]>x[-2]:                                                                                         
		localmax.append(x[-1])                                                                              
		indmax.append(len(x)-1) 
		
	return localmax, indmax

def test_localmax():
	testarr = np.array([2,1,3,1,0,-1,1,4,5,3,2,1,10])
	local_max, ind_max = list_of_local_max(testarr)
	np.testing.assert_array_equal(local_max, [2, 3, 5, 10])
	np.testing.assert_array_equal(ind_max, [0, 2, 8, 12])
	return

def test_nocorner():
	testarr = np.array([1,2,3,4,5,4,3,2,1,0,1,2,3,2,1,0])
	local_max, ind_max = list_of_local_max(testarr)
	np.testing.assert_array_equal(local_max, [5,3])
	np.testing.assert_array_equal(ind_max, [4,12])
	
def test_plateau():
	testarr = np.array([0,0,1,2,2,2,1,1,1,0,0])
	local_max, ind_max = list_of_local_max(testarr)
	np.testing.assert_array_equal(local_max,[2,2])
	np.testing.assert_array_equal(ind_max, [3,5])
	
if __name__=='__main__':
	test_localmax()
	test_nocorner()
	test_plateau()
	
