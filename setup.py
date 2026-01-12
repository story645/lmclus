#!/usr/bin/bash python

"""This file installs lmclus.
""" 

# http://docs.python.org/2.7/library/os.html
import os
# http://docs.python.org/2.7/distutils/setupscript.html
from distutils.core import setup


name = 'lmclus'

setup(name = name,
      version = "0.1",
	  description = "Linear Manifold Clustering",
	  author = "Hannah Aizenman",    
	  author_email = "haizenm00@ccny.cuny.edu",
      packages = ['lmclus'],
      )           
