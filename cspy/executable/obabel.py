import copy
from .executable import AbstractExecutable, ReturnCodeError
from os import environ
import logging
from cspy.util.path import Path
from .locations import which
from subprocess import Popen, PIPE, DEVNULL

OBABEL_EXEC = which("obabel")
LOG = logging.getLogger("obabel")

class Obabel:

    def __init__(self, 
                 input_file,
                 output_file,
                 working_directory=".",
                 options="",
                 timeout=1200.0):
        
        self.timeout = timeout 
        self.input_file = input_file
        self.output_file = output_file
        self.working_directory = working_directory
        self.output_contents = None
        self.log_contents = None
        self.opt_coords = None
        self.error_contents = None
        self.options = options
        
    def run(self, *args):
        env = copy.deepcopy(environ)
        env.update({"OMP_NUM_THREADS": "1"})

        try:
            bashCommand = "obabel {} -O {} {}".format(self.input_file, self.output_file, self.options)
            process = Popen(bashCommand.split(), stdout=DEVNULL, stderr=DEVNULL)
            output, error = process.communicate()

        except ReturnCodeError as e:
            LOG.error("Obabel failed: %s", e)
            self.post_process()
            LOG.debug("Output log: %s", self.output_contents)
            LOG.debug("Input file: %s", self.input_contents)
            LOG.debug("Input geometry: %s", self.input_geometry_contents)
            raise e
            

