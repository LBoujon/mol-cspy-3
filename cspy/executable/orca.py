from .executable import AbstractExecutable, run_subprocess, ReturnCodeError
from cspy.executable.locations import ORCA_EXEC
from cspy.util.path import working_directory, Path
import logging
import os

LOG = logging.getLogger("orca")


class ORCAException(Exception):
    pass


class ORCAInput(object):
    def __init__(self):
        pass


class ORCA(AbstractExecutable):

    _executable_location = ORCA_EXEC
    _JOB_FILE_FMT = "{}.inp"
    _LOG_FILE_FMT = "{}.out"
    _GBW_FILE_FMT = "{}.gbw"
    _XYZ_FILE_FMT = "{}.xyz"
    _PROPERTY_FILE_FMT = "{}.property.txt"

    def __init__(
        self,
        input_file,
        name="job",
        working_directory=".",
        output_file=None,
        keep_gbw=True,
        keep_xyz=True,
    ):
        """
        Parameters
        ----------
        input_file : str
            string of ORCA input format
        output_file : str, optional
            output file to store ORCA output in,
            by default will be returned as the result
        """
        assert isinstance(input_file, str)

        self.name = name
        self.working_directory = working_directory
        self.input_file_contents = input_file
        self.output_file = str(self.log_file)
        if output_file:
            self.output_file = str(output_file)

        self.keep_gbw = keep_gbw
        self.keep_xyz = keep_xyz

        self.log_contents = None
        self.gbw_contents = None
        self.xyz_contents = None
        self.property_contents = None

    @property
    def job_file(self):
        return Path(self.working_directory, self._JOB_FILE_FMT.format(self.name))

    @property
    def log_file(self):
        return Path(self.working_directory, self._LOG_FILE_FMT.format(self.name))

    @property
    def gbw_file(self):
        return Path(self.working_directory, self._GBW_FILE_FMT.format(self.name))

    @property
    def xyz_file(self):
        return Path(self.working_directory, self._XYZ_FILE_FMT.format(self.name))

    @property
    def property_file(self):
        return Path(
            self.working_directory,
            self._PROPERTY_FILE_FMT.format(self.name),
        )

    def write_inputs(self):
        self.job_file.write_text(self.input_file_contents)

    def resolve_dependencies(self):
        self.write_inputs()

    def result(self):
        return self.log_contents

    def post_process(self):
        self.log_contents = self.log_file.read_text()

        output_file = Path(self.output_file)
        if not output_file.exists():
            output_file.write_text(self.log_contents)

        if self.keep_gbw and self.gbw_file.exists():
            self.gbw_contents = self.gbw_file.read_bytes()

        if self.keep_xyz and self.xyz_file.exists():
            self.xyz_contents = self.xyz_file.read_text()

        if self.property_file.exists():
            self.property_contents = self.property_file.read_text()


    def run(self, *args, **kwargs):
        self.resolve_dependencies()

        cmd_list = [
            self._executable_location,
            self._JOB_FILE_FMT.format(self.name),
        ]

        with open(self.log_file, "w") as of:
            with working_directory(self.working_directory):
                command = run_subprocess(
                    cmd_list,
                    stdout=of,
                    timeout=self.timeout,
                )

        self.returncode = command.returncode

        if self.returncode != 0:
            raise ReturnCodeError(
                "Command '{}' exited with return code {}".format(
                    " ".join(cmd_list), self.returncode
                )
            )

        self.post_process()
        return self.returncode