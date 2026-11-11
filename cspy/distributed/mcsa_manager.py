from collections import defaultdict, deque
import logging
import pandas as pd
import os
import time
from cspy.db import CspDataStore
from cspy.configuration import COMMON_SAMPLING_SETTINGS, CONFIG
from cspy.util.time_estimate import strfdelta, timedelta
from cspy.cspympi import WorkQueue
from cspy.cspympi.mcsa_tasks import CSPyTaskTag
import threading
from cspy.cspympi.mcsa_tasks import MinimizedStructure
import ast

LOG = logging.getLogger(__name__)


class MCSA:

    def __init__(
        self,
        workers,
        name,
        spacegroups,
        number_structures=None,
        max_mc_steps=None,
        start_from_files=None,
        status_file="status.txt",
        sg_num=None,
    ):
        self.start_time = time.time()
        self.n_workers = len(workers)
        self.work_queue = WorkQueue(workers)
        self.name = name
        self.sg_num = sg_num
        self.start_from_files = start_from_files
        self.need_restarting = 0
        self.complete = 0
        #JG - when minimization steps < 3 (i.e. standard) valid structures 
        #     won't be loaded from previous database. Therefore, added 
        #     self.max_steps which is then incorporated into restart_from_database.

        self.max_steps = len(CONFIG.get("csp_minimization_step"))
        LOG.info('Started montecarlo simulated annealing CSP for target: "%s"', self.name)

        self.initialize_spacegroups(spacegroups, number_structures=number_structures)
        self.successful_minimizations = {sg: deque() for sg in self.structures}
        self.status_file = status_file
        self.max_mc_steps = max_mc_steps
        self.load_status_file()
        LOG.info("Initial structure table:\n%s", self.structure_table_string())

        self.db_thread = None
        self.db_writer = None
        self.create_databases()

    def initialize_spacegroups(self, spacegroups, number_structures=None):
        if spacegroups in COMMON_SAMPLING_SETTINGS:
            sg = COMMON_SAMPLING_SETTINGS[spacegroups]
            self.structures = {
                x: {
                    "target": sg["number_structures"][x],
                    "valid": 0,
                    "qr_fail": 0,
                    "invalid": 0,
                    "seed": 1,
                    "running": 0,
                    "ttime": 0.0,
                    "mtime": 0.0
                }
                for x in sg["space_group"]
            }
            if number_structures is not None:
                for k, v in self.structures.items():
                    v["target"] = number_structures
        
        elif self.sg_num:
            self.structures = {
                sg: {
                    "target": self.sg_num[sg],
                    "valid": 0,
                    "qr_fail": 0,
                    "invalid": 0,
                    "seed": 1,
                    "running": 0,
                    "ttime": 0.0,
                    "mtime": 0.0
                }
                for sg in self.sg_num.keys()
            }

        else:
            if number_structures is None:
                raise ValueError(
                    "Must set number of structures for custom spacegroup set"
                )
            try:
                spacegroups = [int(x) for x in spacegroups.split()]
                
            except ValueError as e:
                LOG.error("Error interpreting requested spacegroups: %s", e)
                raise ValueError("Invalid spacegroup") from e
            self.structures = {
                x: {
                    "target": number_structures,
                    "valid": 0,
                    "qr_fail": 0,
                    "invalid": 0,
                    "seed": 1,
                    "running": 0,
                    "ttime": 0.0,
                    "mtime": 0.0
                }
                for x in spacegroups
            }
        self.minimized_trials = defaultdict(set)

    def generate_structures(self):
        if self.start_from_files:
            batch_size = 500
            for spacegroup, info in self.structures.items():
                target = info["target"]
                valid = info["valid"]
                running = info["running"]

                to_submit = target - (valid + running)

                start_seed, end_seed = valid + 1, valid + 1 + to_submit

                for min_seed in range(start_seed, end_seed, batch_size):
                    max_seed = min(end_seed, min_seed + batch_size)
                    LOG.debug(
                        "sg: %s, seeds(%d, %d), n = %d",
                        spacegroup,
                        min_seed,
                        max_seed,
                        max_seed - min_seed,
                    )
                    self.work_queue.append_job((
                        CSPyTaskTag.QR,
                        (spacegroup, (min_seed, max_seed), self.name)
                    ))
                    info["running"] += max_seed - min_seed
                    info["seed"] = max_seed

                if to_submit > 0:
                    LOG.debug(
                        "SG(%d): submitting %d more structures (%d, %d, %d)",
                        spacegroup,
                        to_submit,
                        target,
                        valid,
                        running,
                    )
        else:
            batch_size = 500
            for spacegroup, info in self.structures.items():
                target = info["target"]
                valid = info["valid"]
                running = info["running"]

                to_submit = target - (valid + running)

                if to_submit < 0:
                    to_submit = 0

                start_seed, end_seed = info["seed"], info["seed"] + to_submit

                for min_seed in range(start_seed, end_seed, batch_size):
                    max_seed = min(end_seed, min_seed + batch_size)
                    LOG.debug(
                        "sg: %s, seeds(%d, %d), n = %d",
                        spacegroup,
                        min_seed,
                        max_seed,
                        max_seed - min_seed,
                    )
                    self.work_queue.append_job((
                        CSPyTaskTag.QR,
                        (spacegroup, (min_seed, max_seed), self.name)
                    ))
                    info["running"] += max_seed - min_seed
                    info["seed"] = max_seed

                if to_submit > 0:
                    LOG.debug(
                        "SG(%d): submitting %d more structures (%d, %d, %d)",
                        spacegroup,
                        to_submit,
                        target,
                        valid,
                        running,
                    )

    def active_seed_count(self):
        return sum(v["running"] for v in self.structures.values())

    def valid_structure_count(self):
        return sum(v["valid"] for v in self.structures.values())

    def invalid_structure_count(self):
        return sum(v["invalid"] for v in self.structures.values())

    def qr_fail_structure_count(self):
        return sum(v["qr_fail"] for v in self.structures.values())

    def create_databases(self):
        from cspy.db.datastore_writer import MCSADatastoreWriter

        LOG.info("Setting up database files")
        for sg in self.structures:
            filename = f"{self.name}-{sg}.db"
            if not os.path.exists(filename):
                ds = CspDataStore.create_and_connect(filename)
                ds.disconnect()
            else:
                self.restart_from_database(sg, filename)
        self.db_writer = MCSADatastoreWriter(
            self.successful_minimizations,
            filename_format=f"{self.name}-{{db_id}}.db",
            interval=0.5,
        )
        self.db_thread = threading.Thread(
            target=self.db_writer.run, name=f"{self.name}-dbworker"
        )
        self.db_thread.start()

    def restart_from_database(self, sg, filename):
        ds = CspDataStore(filename)

        seeds = ds.query(
            "select distinct(trial_number) from trial_structure"
        ).fetchall()

        required_seeds = len(seeds)

        for (seed, ) in seeds:
            data = (filename, sg, seed, required_seeds)
            self.work_queue.prepend_job((CSPyTaskTag.RESTART, data))

        LOG.info(f"Finding active seeds. {self.need_restarting+self.complete}/{required_seeds}")

        while self.need_restarting + self.complete < required_seeds:
            self.work_queue.do_work()
            for result in self.work_queue.results:
                self.process_result(result)

            time.sleep(1)
            continue

        LOG.info(f"Seeds complete: {self.complete}, Seeds incomplete: {self.need_restarting}")
        
        (x,) = ds.query(
            "select max(trial_number) from trial_structure"
        ).fetchall()[0]
        if x is not None:
            self.structures[sg]["seed"] = int(x) + 1
            (nvalid,) = ds.query(
                "select count(*) from trial_structure "
                "where minimization_step={}".format(self.max_mc_steps)
            ).fetchall()[0]
            LOG.info(f"SG: {sg}, valid {nvalid}")
            self.structures[sg]["valid"] = int(nvalid)
        ds.disconnect()

    def structure_table_string(self):
        df = pd.DataFrame.from_dict(self.structures, orient="index")
        df.mtime = df.mtime.round(2)
        df.ttime = df.ttime.round(2)
        df = df.applymap(str)
        return df.to_string()

    def update_status(self):
        stat_string = self.structure_table_string()
        LOG.debug("Current status:\n%s", stat_string)
        with open(self.status_file, "w") as f:
            f.write(stat_string + "\n")
            f.write(f"\n{self.estimated_time_remaining()}")

    def load_status_file(self):
        if os.path.exists(self.status_file):
            LOG.info("Loading structure table from %s", self.status_file)
            LOG.info("qr_fail and invalid counts may not be accurate when restarting!")
            table_data = pd.read_table(
                self.status_file, skipfooter=1, sep="\s+", engine="python"
            )
            for r in table_data.itertuples():
                sg = r.Index
                if sg not in self.structures:
                    continue
                self.structures[sg]["ttime"] = r.ttime
                self.structures[sg]["mtime"] = r.mtime
                # Unless we start storing which structures failed,
                # we cannot do the following as it will skip some possible
                # valid seeds.
                # self.structures[sg]["valid"] = r.valid
                # self.structures[sg]["qr_fail"] = r.qr_fail
                # self.structures[sg]["invalid"] = r.invalid
                # self.structures[sg]["seed"] = r.seed - r.running

    def process_result(self, result):
        """When overriding this method make sure it is FAST"""
        task_type, result, ttime = result
        if task_type == CSPyTaskTag.QR:
            sg, crystals = result
            sginfo = self.structures[sg]
            nsuccess = 0
            nfail = 0
            for c in crystals:
                if c is None:
                    nfail += 1
                else:
                    nsuccess += 1
                    self.work_queue.prepend_job((CSPyTaskTag.OPT, c))
                    LOG.debug(
                        "Added minimization: sg %s seed %s", sg, c.trial_number
                    )
            sginfo["running"] -= nfail
            sginfo["invalid"] += nfail
            sginfo["qr_fail"] += nfail
            sginfo["ttime"] += ttime

        elif task_type == CSPyTaskTag.OPT:
            valid, crystals = result
            sg = crystals[0].spacegroup
            sginfo = self.structures[sg]
            trial_number = crystals[0].trial_number
            LOG.debug("Processing result: sg %s seed %s", sg, trial_number)


            if trial_number not in self.minimized_trials[sg]:
                self.minimized_trials[sg].add(trial_number)
            
            if valid:
                for c in crystals:

                    if c.minimization_step < 0:
                        continue

                    self.successful_minimizations[c.spacegroup].append(c)
                    if c.time == c.time:
                        self.structures[c.spacegroup]["mtime"] += c.time

                if crystals[-1].minimization_step < self.max_mc_steps:
                    self.work_queue.prepend_job((CSPyTaskTag.OPT, crystals[-1]))
                else:
                    num_valid = sginfo['valid']
                    LOG.info(num_valid)
                    sginfo['valid'] += 1
                    sginfo["running"] -= 1

            else:
                sginfo["running"] -= 1
                sginfo["invalid"] += 1
                        
            sginfo["ttime"] += ttime
            
        elif task_type == CSPyTaskTag.RESTART:
            (crystal, required_seeds) = result
            if crystal is not None:
                self.work_queue.append_job((CSPyTaskTag.OPT, crystal))
                self.need_restarting += 1
            else:
                self.complete += 1
            
            LOG.info(f"Seed processed. {self.need_restarting+self.complete}/{required_seeds}")
            

    def estimated_time_remaining(self, spacegroups=None):
        eta = None
        if spacegroups is None:
            spacegroups = self.structures.keys()

        time_remaining = {}
        nvalid = 0
        ntarget = 0
        total_time = 0.0
        for sg in spacegroups:
            i = self.structures[sg]
            if i["valid"] < i["target"]:
                nvalid += i["valid"]
                ntarget += i["target"]
                if i["valid"] > 0:
                    time_remaining[sg] = (i["target"] / i["valid"] - 1.0) * i["ttime"]
                    total_time += i["ttime"]

        if nvalid == ntarget:
            eta = "complete"
        elif nvalid > 0:
            total = int((ntarget / nvalid - 1.0) * total_time / self.n_workers)
            time_fmt = "{d}d {h}h {m}m {s}s"
            eta = strfdelta(timedelta(seconds=total), time_fmt)
        heading = "ETA: "
        return f"{self.n_workers} MPI workers. {heading}{eta}"

    def run(self):
        self.generate_structures()

        previous_idle = len(self.work_queue.idle)
        previous_running = len(self.work_queue.running)
        previous_jobq = self.work_queue.num_jobs

        # keeping running if there are jobs to do or if there are
        # completed results to gather
        while not self.work_queue.done:

            self.work_queue.do_work()
            if len(self.work_queue.idle) != previous_idle or \
                len(self.work_queue.running) != previous_running or \
                self.work_queue.num_jobs != previous_jobq:
                LOG.info(f"MPI idle: {len(self.work_queue.idle)}, "
                    f"MPI running: {len(self.work_queue.running)}, "
                    f"jobqueue: {self.work_queue.num_jobs} ")
                previous_idle = len(self.work_queue.idle)
                previous_running = len(self.work_queue.running)
                previous_jobq = self.work_queue.num_jobs
                
            time.sleep(1)

            for result in self.work_queue.results:
                self.process_result(result)
            self.generate_structures()

            self.update_status()

        self.shutdown()

    def total_cpu_time(self):
        return sum(x["ttime"] for x in self.structures.values())

    def total_minimization_time(self):
        return sum(x["mtime"] for x in self.structures.values())

    def shutdown(self):
        LOG.info("Waiting to finish writing database...")
        if self.db_thread is not None:
            self.db_writer.complete = True
            self.db_thread.join()
        LOG.info("Done writing databases")
        LOG.info("%d valid minimizations", self.valid_structure_count())
        LOG.info("%d failed quasi-random seeds", self.qr_fail_structure_count())
        LOG.info(
            "%d invalid minimizations",
            self.invalid_structure_count() - self.qr_fail_structure_count(),
        )
        LOG.info("Final structure table\n%s", self.structure_table_string())
        endtime = time.time()
        time_fmt = "{d}d {h}h {m}m {s}s"
        LOG.info("CSP complete!")
        LOG.info(
            "Walltime (this run): %s",
            strfdelta(timedelta(seconds=endtime - self.start_time), time_fmt),
        )
        ttime = self.total_cpu_time()
        mtime = self.total_minimization_time()
        LOG.info("Total CPU time: %s", strfdelta(timedelta(seconds=ttime), time_fmt))
        LOG.info(
            "Valid structures CPU time: %s",
            strfdelta(timedelta(seconds=mtime), time_fmt),
        )
        self.work_queue.terminate_workers()
