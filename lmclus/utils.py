#!/usr/bin/env python
#
# utils.py
#
# Hannah Aizenman, 2011-06
#
# http://www.opensource.org/licenses/bsd-license.php

"""Routines for directory maintenance, logging, and alerts. 
"""

__docformat__ = "restructuredtext"

# http://docs.python.org/2.7/library/os.html
import os
# http://docs.python.org/2.7/library/shutil.html
import shutil

def new_dir(new_path):
    """
    Creates a blank directory with a path new_path, deleting
    any directories that already exist.
    
    Parameters
    ----------
    new_path: str
        path to new folder
            
    """
    if os.path.exists(new_path):
            shutil.rmtree(new_path)
    os.mkdir(new_path)
    return 

def create_folder(save_path, overwrite = False):
    """Manages creating folders
    
    Parameters
    ----------
    save_path: str
        path to folder being created
    overwrite: bool, optional
        overwrite an existing folder 
   
    """
    if overwrite:
        new_dir(save_path)
    elif not os.path.exists(save_path):
        os.mkdir(save_path)
    else:
        pass
    return
                                                             
   
# http://docs.python.org/2.7/library/logging.html
import logging
# http://docs.python.org/2.7/library/logging.handlers.html
import logging.handlers

# User can change this through ccplib.misc.utils.logname = name
# Must be set before unpack methods are called
# should probably switch to using a .conf file:
# http://docs.python.org/library/logging.config.html#logging-config-api

LOGNAME = 'lmcluster'

def setup_logging(save_path, scrnlog=True, txtlog=True, loglevel=logging.INFO):
    """sets up a log in the logging directory,
    
    Parameters
    ----------
    save_path: str
        folder for saving out log files
    scrnlog: bool, optiona
        write out log to screen
    txtlog: bool, optional
        write log to file
    loglevel: logging object, optional
        log debug level
        
        
    Returns
    ----------
    log: logger object
        logger object for attaching logs to
    
        
    See Also
    ----------
    logging: python logging library
    
    Notes
    ----------
    adds new logs on every run, so an old log gets a number added to it.
    ex: ccp.log becomes ccp.log.1
        
    """
   
    log = logging.getLogger(LOGNAME)
    log.setLevel(logging.INFO)
   
    log_format_str = "%(asctime)s - %(levelname)s :: %(message)s"
    log_formatter = logging.Formatter(log_format_str)
   
    lgfn = ".".join([LOGNAME, 'log'])
   
    if txtlog:
        logdir = os.path.join(save_path, 'logs')
        if not os.path.exists(logdir):
            os.mkdir(logdir)
        txt_handler = logging.handlers.RotatingFileHandler(
                                os.path.join(logdir, lgfn), backupCount=5)
        txt_handler.doRollover()
        txt_handler.setLevel(logging.INFO)
        txt_handler.setFormatter(log_formatter)
        log.addHandler(txt_handler)
        log.info("Logger initialised.")
           
    if scrnlog:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(loglevel)
        console_handler.setFormatter(log_formatter)
        log.addHandler(console_handler)
    return log
        
# http://docs.python.org/2.7/library/smtplib.html    
import smtplib                                          
                                                       
def alert(body, username, password, recipient):
    """Sends an email alert (using gmail) to user after job failure or completion.
    
    Parameters
    ----------
    body: str
        message body
    username: str
        gmail username 
    password: str
        gmail password 
    recipient: str
        email address for recipient of email
    
        
    See Also
    ----------
    smtplib: python standard lib for handling smtp
    
    
    Notes
    ----------
    Can also be used for text messages if cell phone email address is used.
    
    """
    mail_server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
    mail_server.set_debuglevel(1)                        
    mail_server.login(username, password)              
    try:                                                
        mail_server.sendmail(username, recipient, body)        
    finally:                                            
        mail_server.quit()    
