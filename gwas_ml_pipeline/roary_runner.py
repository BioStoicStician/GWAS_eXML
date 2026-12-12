"""Run Roary on the Prokka GFF files produced by BactSpadProk."""

import os
import shlex
import shutil
import subprocess
import time


class Roary_Runner_Class:
    """Batch pangenome clustering of annotated genomes with Roary.

    Reads the ``Prokka_Annotated_Files/`` folder that BactSpadProk writes and
    produces a Roary output folder containing ``gene_presence_absence.csv``.
    """

    GFF_EXTENSIONS = (".gff", ".gff3")
    PRESENCE_CSV = "gene_presence_absence.csv"

    def __init__(
        self,
        base_path=None,
        gff_dir=None,
        output_dir=None,
        threads=8,
        identity=95,
        core_definition=99,
        split_paralogs=True,
        align_core=False,
        skip_existing=False,
        dry_run=False,
        extra_args=None,
    ):
        if base_path is None and gff_dir is None:
            base_path = input(
                "Please enter your BactSpadProk workspace directory (base path): "
            ).strip()

        self.base_path = (
            os.path.abspath(os.path.expanduser(base_path)) if base_path else None
        )

        if gff_dir is None:
            gff_dir = os.path.join(self.base_path, "Prokka_Annotated_Files")
        self.gff_dir = os.path.abspath(os.path.expanduser(gff_dir))

        if output_dir is None:
            parent = self.base_path if self.base_path else os.path.dirname(self.gff_dir)
            output_dir = os.path.join(parent, "Roary_Output")
        self.output_dir = os.path.abspath(os.path.expanduser(output_dir))

        self.threads = int(threads)
        self.identity = int(identity)
        self.core_definition = int(core_definition)
        self.split_paralogs = bool(split_paralogs)
        self.align_core = bool(align_core)
        self.skip_existing = bool(skip_existing)
        self.dry_run = bool(dry_run)
        self.extra_args = list(extra_args) if extra_args else []

    @property
    def presence_absence_path(self):
        """Path to the gene presence/absence table Roary writes."""
        return os.path.join(self.output_dir, self.PRESENCE_CSV)

    def collect_gff_files(self):
        """Return the sorted GFF files that will be passed to Roary."""
        if not os.path.isdir(self.gff_dir):
            raise FileNotFoundError(
                f"GFF input directory not found: {self.gff_dir}\n"
                "Expected BactSpadProk output at <base_path>/Prokka_Annotated_Files/<prefix>.gff"
            )

        gff_files = sorted(
            os.path.join(self.gff_dir, entry)
            for entry in os.listdir(self.gff_dir)
            if not entry.startswith(".")
            and entry.lower().endswith(self.GFF_EXTENSIONS)
            and os.path.isfile(os.path.join(self.gff_dir, entry))
        )
        return gff_files

    def _build_command(self, gff_files):
        cmd = [
            "roary",
            "-p", str(self.threads),
            "-i", str(self.identity),
            "-cd", str(self.core_definition),
            "-f", self.output_dir,
            "-v",
        ]
        if not self.split_paralogs:
            cmd.append("-s")
        if self.align_core:
            cmd.extend(["-e", "-n"])
        if self.extra_args:
            cmd.extend(self.extra_args)
        cmd.extend(gff_files)
        return cmd

    def run(self):
        """Run Roary over every GFF file in the input folder."""
        gff_files = self.collect_gff_files()

        if not gff_files:
            print(f"[WARN] No .gff files found inside {self.gff_dir}")
            return {"status": "empty", "gff_count": 0, "output_dir": self.output_dir}

        if len(gff_files) < 3:
            print(
                f"[WARN] Only {len(gff_files)} genome(s) found. Roary needs several "
                "genomes before a pangenome is meaningful."
            )

        if self.skip_existing and os.path.isfile(self.presence_absence_path):
            print(f"[SKIP] Roary output already present: {self.presence_absence_path}")
            return {
                "status": "skipped",
                "gff_count": len(gff_files),
                "output_dir": self.output_dir,
            }

        if os.path.isdir(self.output_dir):
            print(
                f"[WARN] Output folder already exists: {self.output_dir}\n"
                "        Roary will not overwrite it; it writes to a suffixed folder "
                "instead (e.g. Roary_Output_1). Move or remove the old folder, or pass "
                "--skip-existing to reuse it."
            )

        command_list = self._build_command(gff_files)

        print("=" * 85)
        print("  GWAS_ML_PIPELINE :: ROARY PANGENOME")
        print(f"  GFF Directory : {self.gff_dir}")
        print(f"  Genomes       : {len(gff_files)}")
        print(f"  Output Folder : {self.output_dir}")
        print(f"  Command       : {shlex.join(command_list[:-len(gff_files)])} <{len(gff_files)} gff files>")
        print("=" * 85)

        if self.dry_run:
            return {
                "status": "dry-run",
                "gff_count": len(gff_files),
                "output_dir": self.output_dir,
                "command": command_list,
            }

        if shutil.which("roary") is None:
            raise EnvironmentError(
                "roary was not found on PATH. Activate the pipeline environment "
                "(e.g. `conda activate gwas_ml_pipeline`) or install it with "
                "`conda install -c bioconda roary`."
            )

        start_time = time.time()
        result = subprocess.run(command_list, check=False)
        elapsed = time.time() - start_time

        if result.returncode != 0:
            print(f"[ERROR] Roary exited with code {result.returncode} after {elapsed:.1f}s")
            return {
                "status": "failed",
                "returncode": result.returncode,
                "gff_count": len(gff_files),
                "output_dir": self.output_dir,
            }

        print(f"[OK] Roary finished in {elapsed:.1f}s")
        if os.path.isfile(self.presence_absence_path):
            print(f"[OK] Presence/absence table: {self.presence_absence_path}")
        else:
            print(
                f"[WARN] Roary reported success but {self.PRESENCE_CSV} is missing from "
                f"{self.output_dir}. Check whether Roary wrote to a suffixed folder."
            )

        return {
            "status": "succeeded",
            "gff_count": len(gff_files),
            "output_dir": self.output_dir,
            "elapsed_seconds": elapsed,
        }
