
"""
CICIoT2023 multi-CSV sampler with custom per-class percentages.

Two modes:
  1) combine_csv(...)          -> per-file sampling (simple, fast)
  2) combine_csv_global(...)   -> global-accurate sampling (two-pass reservoir)

You can choose whether your percentages apply to:
  - the original (34 labels = 33 attacks + BenignTraffic), or
  - the reduced 8-class labels after mapping.

Edit the PERCENT MAPS below. All classes are listed.
"""

import os
import glob
import math
import random
import numpy as np
import pandas as pd

# =========================
# ---- USER SETTINGS  -----
# =========================

# Folder containing many CSVs
DATASET_DIRECTORY = os.environ.get("HFEB_SOURCE_CSV_DIR", "data/source_csv")

# Output base path (files will be named with _34/_8/_2 endings)
OUTPUT_PREFIX_PER_FILE   = os.environ.get("HFEB_SAMPLE_PREFIX", "data/sampled/custom_percent")
OUTPUT_PREFIX_GLOBAL     = os.environ.get("HFEB_GLOBAL_SAMPLE_PREFIX", "data/sampled/custom_percent_global")

# Apply percentages on which label space?
#   "original" -> on the raw label (34 labels)
#   "reduced8" -> on the 8-class reduced label
APPLY_PERCENT_ON = "original"   # change to "reduced8" if you prefer

# Reproducibility
RAND_SEED = 123

# Chunk size for global two-pass mode
CHUNK_ROWS = 10000_000

# Optional per-class floor/cap (applied after % rounding)
MIN_PER_CLASS = None     # e.g., 50
MAX_PER_CLASS = None     # e.g., 20000

# =========================
# ---- FULL PERCENT MAPS --
# =========================
# Set your desired percentages (0–100). Unlisted classes use DEFAULT_PERCENT (below),
# but here we list ALL so you can easily edit.

# =========================
# ---- FULL PERCENT MAPS --
# =========================
# Set your desired percentages (0–100). Unlisted classes use DEFAULT_PERCENT (below),
# but here we list ALL so you can easily edit.

# --- ORIGINAL 34 labels (exact strings) ---
PERCENT_MAP_ORIGINAL = {
    # DDoS family
    'DDoS-RSTFINFlood':       6.0,
    'DDoS-PSHACK_Flood':      6.0,
    'DDoS-SYN_Flood':         6.0,
    'DDoS-UDP_Flood':         6.0,
    'DDoS-TCP_Flood':         6.0,
    'DDoS-ICMP_Flood':        6.0,
    'DDoS-SynonymousIP_Flood':6.0,
    'DDoS-ACK_Fragmentation': 6.00,
    'DDoS-UDP_Fragmentation': 6.0,
    'DDoS-ICMP_Fragmentation':6.0,
    'DDoS-SlowLoris':         6.0,
    'DDoS-HTTP_Flood':        6.0,

    # DoS family
    'DoS-UDP_Flood':          6.0,
    'DoS-SYN_Flood':          6.0,
    'DoS-TCP_Flood':          6.00,
    'DoS-HTTP_Flood':         6.0,

    # Mirai family
    'Mirai-greeth_flood':     6.0,
    'Mirai-greip_flood':      6.0,
    'Mirai-udpplain':         6.0,

    # Recon/Scanning
    'Recon-PingSweep':        6.0,
    'Recon-OSScan':           6.0,
    'Recon-PortScan':         6.0,
    'VulnerabilityScan':      6.0,
    'Recon-HostDiscovery':    6.0,

    # Spoofing / MITM
    'DNS_Spoofing':           6.0,
    'MITM-ArpSpoofing':       6.0,

    # Benign
    'BenignTraffic':          6.0,

    # Web / BruteForce
    'BrowserHijacking':       6.0,
    'Backdoor_Malware':       6.0,
    'XSS':                    6.0,
    'Uploading_Attack':       6.0,
    'SqlInjection':           6.0,
    'CommandInjection':       6.0,
    'DictionaryBruteForce':   6.0,
}

# --- Reduced 8 labels (optional if APPLY_PERCENT_ON="reduced8") ---
PERCENT_MAP_REDUCED8 = {
    'DDoS':        6.0,
    'DoS':         6.0,
    'Mirai':       6.0,
    'Recon':       6.0,
    'Spoofing':    6.0,
    'Benign':      6.0,
    'Web':         6.0,
    'BruteForce':  6.0,
}

# Default percent for any class not specified in the chosen map.
# (Since we list all, this is mostly a safety net.)
DEFAULT_PERCENT = 50.0


# =========================
# ---- YOUR MAPPINGS  -----
# =========================

# IANA protocol mapping (safe get)
iana_map = {
    "0": "HOPOPT", "1": "ICMP", "2": "IGMP", "3": "GGP", "4": "IPv4", "5": "ST",
    "6": "TCP", "7": "CBT", "8": "EGP", "9": "IGP", "10": "BBN-RCC-MON", "11": "NVP-II",
    "12": "PUP", "13": "ARGUS (deprecated)", "14": "EMCON", "15": "XNET", "16": "CHAOS",
    "17": "UDP", "18": "MUX", "19": "DCN-MEAS", "20": "HMP", "21": "PRM", "22": "XNS-IDP",
    "23": "TRUNK-1", "24": "TRUNK-2", "25": "LEAF-1", "26": "LEAF-2", "27": "RDP",
    "28": "IRTP", "29": "ISO-TP4", "30": "NETBLT", "31": "MFE-NSP", "32": "MERIT-INP",
    "33": "DCCP", "34": "3PC", "35": "IDPR", "36": "XTP", "37": "DDP", "38": "IDPR-CMTP",
    "39": "TP++", "40": "IL", "41": "IPv6", "42": "SDRP", "43": "IPv6-Route",
    "44": "IPv6-Frag", "45": "IDRP", "46": "RSVP", "47": "GRE", "48": "DSR", "49": "BNA",
    "50": "ESP", "51": "AH", "52": "I-NLSP", "53": "SWIPE (deprecated)", "54": "NARP",
    "55": "MOBILE", "56": "TLSP", "57": "SKIP", "58": "IPv6-ICMP", "59": "IPv6-NoNxt",
    "60": "IPv6-Opts", "62": "CFTP", "64": "SAT-EXPAK", "65": "KRYPTOLAN", "66": "RVD",
    "67": "IPPC", "69": "SAT-MON", "70": "VISA", "71": "IPCV", "72": "CPNX", "73": "CPHB",
    "74": "WSN", "75": "PVP", "76": "BR-SAT-MON", "77": "SUN-ND", "78": "WB-MON",
    "79": "WB-EXPAK", "80": "ISO-IP", "81": "VMTP", "82": "SECURE-VMTP", "83": "VINES",
    "84": "IPTM", "85": "NSFNET-IGP", "86": "DGP", "87": "TCF", "88": "EIGRP",
    "89": "OSPFIGP", "90": "Sprite-RPC", "91": "LARP", "92": "MTP", "93": "AX.25",
    "94": "IPIP", "95": "MICP (deprecated)","96": "SCC-SP", "97": "ETHERIP", "98": "ENCAP",
    "100": "GMTP", "101": "IFMP", "102": "PNNI", "103": "PIM", "104": "ARIS", "105": "SCPS",
    "106": "QNX", "107": "A/N", "108": "IPComp", "109": "SNP", "110": "Compaq-Peer",
    "111": "IPX-in-IP", "112": "VRRP", "113": "PGM", "114": "", "115": "L2TP", "116": "DDX",
    "117": "IATP", "118": "STP", "119": "SRP", "120": "UTI", "121": "SMP",
    "122": "SM (deprecated)", "123": "PTP","124": "ISIS over IPv4", "125": "FIRE",
    "126": "CRTP", "127": "CRUDP", "128": "SSCOPMCE", "129": "IPLT", "130": "SPS",
    "131": "PIPE", "132": "SCTP",  "133": "FC", "134": "RSVP-E2E-IGNORE",
    "135": "Mobility Header", "136": "UDPLite", "137": "MPLS-in-IP", "138": "manet",
    "139": "HIP", "140": "Shim6", "141": "WESP", "142": "ROHC", "143": "Ethernet",
    "144": "AGGFRAG", "145": "NSH"
}

def iana_convert(df: pd.DataFrame) -> pd.DataFrame:
    # Safe map: unknowns -> original numeric string
    def _map(num):
        try:
            key = str(int(num))
        except Exception:
            key = str(num)
        return iana_map.get(key, key)
    if "Protocol Type" in df.columns:
        df["Protocol Type"] = df["Protocol Type"].apply(_map)
    return df

# Convert to reduced space dtypes to save data
dtypes = {
    'flow_duration': np.float32,
    'Header_Length': np.uint32,
    'Protocol Type': str,
    'Duration': np.float32,
    'Rate': np.uint32,
    'Srate': np.uint32,
    'Drate': np.float32,
    'fin_flag_number': np.bool_,
    'syn_flag_number': np.bool_,
    'rst_flag_number': np.bool_,
    'psh_flag_number': np.bool_,
    'ack_flag_number': np.bool_,
    'ece_flag_number': np.bool_,
    'cwr_flag_number': np.bool_,
    'ack_count': np.float16,
    'syn_count': np.float16,
    'fin_count': np.uint16,
    'urg_count': np.uint16,
    'rst_count': np.uint16,
    'HTTP': np.bool_,
    'HTTPS': np.bool_,
    'DNS': np.bool_,
    'Telnet': np.bool_,
    'SMTP': np.bool_,
    'SSH': np.bool_,
    'IRC': np.bool_,
    'TCP': np.bool_,
    'UDP': np.bool_,
    'DHCP': np.bool_,
    'ARP': np.bool_,
    'ICMP': np.bool_,
    'IPv': np.bool_,
    'LLC': np.bool_,
    'Tot sum': np.float32,
    'Min': np.float32,
    'Max': np.float32,
    'AVG': np.float32,
    'Std': np.float32,
    'Tot size': np.float32,
    'IAT': np.float32,
    'Number': np.float32,
    'Magnitue': np.float32,
    'Radius': np.float32,
    'Covariance': np.float32,
    'Variance': np.float32,
    'Weight': np.float32,
    'label': str
}

def convert_dtype(df: pd.DataFrame) -> pd.DataFrame:
    # Cast using the original column names first
    for col, typ in dtypes.items():
        if col in df.columns:
            df[col] = df[col].astype(typ)
    # Standardize column names to snake_case lowercase
    df.columns = df.columns.str.lower().str.replace(' ', '_')
    return df

# Reduced label map (8 classes) and 2-class view
reduced_labels = {
    'DDoS-RSTFINFlood': 'DDoS', 'DDoS-PSHACK_Flood': 'DDoS', 'DDoS-SYN_Flood': 'DDoS',
    'DDoS-UDP_Flood': 'DDoS', 'DDoS-TCP_Flood': 'DDoS', 'DDoS-ICMP_Flood': 'DDoS',
    'DDoS-SynonymousIP_Flood': 'DDoS', 'DDoS-ACK_Fragmentation': 'DDoS',
    'DDoS-UDP_Fragmentation': 'DDoS', 'DDoS-ICMP_Fragmentation': 'DDoS',
    'DDoS-SlowLoris': 'DDoS', 'DDoS-HTTP_Flood': 'DDoS',
    'DoS-UDP_Flood': 'DoS', 'DoS-SYN_Flood': 'DoS', 'DoS-TCP_Flood': 'DoS', 'DoS-HTTP_Flood': 'DoS',
    'Mirai-greeth_flood': 'Mirai', 'Mirai-greip_flood': 'Mirai', 'Mirai-udpplain': 'Mirai',
    'Recon-PingSweep': 'Recon', 'Recon-OSScan': 'Recon', 'Recon-PortScan': 'Recon',
    'VulnerabilityScan': 'Recon', 'Recon-HostDiscovery': 'Recon',
    'DNS_Spoofing': 'Spoofing', 'MITM-ArpSpoofing': 'Spoofing',
    'BenignTraffic': 'Benign',
    'BrowserHijacking': 'Web', 'Backdoor_Malware': 'Web', 'XSS': 'Web',
    'Uploading_Attack': 'Web', 'SqlInjection': 'Web', 'CommandInjection': 'Web',
    'DictionaryBruteForce': 'BruteForce'
}

def label_map(df_34: pd.DataFrame):
    """
    Returns three frames:
      df_34: original label space (unchanged)
      df_8:  reduced 8-class label space (label column replaced)
      df_2:  adds boolean column 'benign' (True if label == BenignTraffic), drops original label
    """
    df_8 = df_34.copy()
    df_2 = df_34.copy()

    # 8-class reduced label
    df_8['label'] = df_8['label'].apply(lambda attack_name: reduced_labels[attack_name])

    # 2-class boolean (and drop original label)
    df_2['benign'] = df_2['label'].apply(lambda attack: bool(attack == 'BenignTraffic'))
    df_2['benign'] = df_2['benign'].astype(bool)
    df_2 = df_2.drop(['label'], axis=1)

    return df_34, df_8, df_2


# =========================
# ---- UTILITIES ----------
# =========================

def write_helper(dfs_tuple, out_prefix: str, append: bool = True):
    """
    Writes three CSVs side-by-side:
      {out_prefix}_34.csv
      {out_prefix}_8.csv
      {out_prefix}_2.csv

    If append=True and files exist, we append without headers.
    """
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    df_34, df_8, df_2 = dfs_tuple

    paths = [f"{out_prefix}_34.csv", f"{out_prefix}_8.csv", f"{out_prefix}_2.csv"]
    dfs   = [df_34, df_8, df_2]
    for path, df in zip(paths, dfs):
        write_header = not (append and os.path.exists(path))
        mode = 'a' if (append and os.path.exists(path)) else 'w'
        df.to_csv(path, index=False, mode=mode, header=write_header)


def list_csv_files(folder: str) -> list[str]:
    csv_files = [k for k in os.listdir(folder) if k.endswith('.csv')]
    csv_files.sort()
    return csv_files


# =========================
# ---- SAMPLERS -----------
# =========================

def _targets_from_percents(counts: pd.Series,
                           percent_map: dict,
                           default_percent: float,
                           min_per_class=None,
                           max_per_class=None) -> dict:
    """Turn class counts into target sample sizes per class."""
    targets = {}
    for cls, total in counts.items():
        pct = float(percent_map.get(cls, default_percent))
        pct = max(0.0, min(100.0, pct))
        n = int(math.floor(total * pct / 100.0))
        if min_per_class is not None:
            n = max(n, int(min_per_class))
        if max_per_class is not None:
            n = min(n, int(max_per_class))
        n = min(n, int(total))
        if n > 0:
            targets[cls] = n
    return targets


def sample_rows(df: pd.DataFrame,
                percent_rows: float | None = None,
                *,
                percent_map: dict | None = None,
                default_percent: float = 0.0,
                min_per_class=None,
                max_per_class=None,
                random_state: int = RAND_SEED,
                apply_on: str = "original") -> pd.DataFrame:
    """
    Per-file sampler. If `percent_map` is None -> old behavior (same frac/class).
    If apply_on == "reduced8", it temporarily maps labels to reduced classes
    for the purpose of selecting counts.
    """
    rng = random_state

    if percent_map is None:
        # old behavior: same fraction per class
        out = []
        for label, g in df.groupby('label', sort=False):
            smp = g.sample(frac=percent_rows, random_state=rng)
            out.append(smp)
        return pd.concat(out, ignore_index=True).sample(frac=1.0, random_state=rng)

    # NEW behavior: per-class percentages
    if apply_on == "reduced8":
        # create a helper column with reduced labels
        reduced = df['label'].map(reduced_labels)
        counts = reduced.value_counts(dropna=False)
        targets = _targets_from_percents(counts, percent_map, default_percent,
                                         min_per_class, max_per_class)
        out = []
        for rlab, g in df.groupby(reduced, sort=False):
            n = targets.get(rlab, 0)
            if n > 0:
                out.append(g.sample(n=n, replace=False, random_state=rng))
        if not out:
            return df.iloc[0:0].copy()
        return pd.concat(out, ignore_index=True).sample(frac=1.0, random_state=rng)

    # apply_on == "original"
    counts = df['label'].value_counts(dropna=False)
    targets = _targets_from_percents(counts, percent_map, default_percent,
                                     min_per_class, max_per_class)
    out = []
    for label, g in df.groupby('label', sort=False):
        n = targets.get(label, 0)
        if n > 0:
            out.append(g.sample(n=n, replace=False, random_state=rng))
    if not out:
        return df.iloc[0:0].copy()
    return pd.concat(out, ignore_index=True).sample(frac=1.0, random_state=rng)


# =========================
# ---- PIPELINES ----------
# =========================

def preprocess_block(df_block: pd.DataFrame):
    """
    Run your transforms: IANA -> dtype -> label maps.
    Returns (df_34, df_8, df_2)
    """
    return label_map(
        convert_dtype(
            iana_convert(df_block)
        )
    )

def combine_csv(csv_files: list[str]):
    """
    Per-file sampling (simple): each file is sampled by per-class %,
    then transformed and appended to output.
    """
    random_state = RAND_SEED

    # Choose the percent map based on APPLY_PERCENT_ON
    percent_map = PERCENT_MAP_REDUCED8 if APPLY_PERCENT_ON == "reduced8" else PERCENT_MAP_ORIGINAL

    # First file (create/overwrite outputs)
    df0 = pd.read_csv(os.path.join(DATASET_DIRECTORY, csv_files[0]))
    sampled0 = sample_rows(
        df0,
        percent_rows=None,             # ignored when percent_map is provided
        percent_map=percent_map,
        default_percent=DEFAULT_PERCENT,
        min_per_class=MIN_PER_CLASS,
        max_per_class=MAX_PER_CLASS,
        random_state=random_state,
        apply_on=APPLY_PERCENT_ON
    )
    write_helper(preprocess_block(sampled0), OUTPUT_PREFIX_PER_FILE, append=False)
    del df0, sampled0

    print("Appending into per-file custom_percent CSVs")
    # Subsequent files (append)
    for csv in csv_files[1:]:
        print(".", end="", flush=True)
        df = pd.read_csv(os.path.join(DATASET_DIRECTORY, csv))
        sampled = sample_rows(
            df,
            percent_rows=None,
            percent_map=percent_map,
            default_percent=DEFAULT_PERCENT,
            min_per_class=MIN_PER_CLASS,
            max_per_class=MAX_PER_CLASS,
            random_state=random_state,
            apply_on=APPLY_PERCENT_ON
        )
        write_helper(preprocess_block(sampled), OUTPUT_PREFIX_PER_FILE, append=True)
        del df, sampled
    print("\nDone (per-file).")

def combine_csv_global(csv_files: list[str],
                       chunk_rows: int = CHUNK_ROWS):
    """
    Global-accurate sampling: match per-class % across all CSVs combined.
    Two passes: (1) count -> targets, (2) reservoir sampling.
    You can apply percentages in original or reduced8 space.
    """
    random.seed(RAND_SEED)

    percent_map = PERCENT_MAP_REDUCED8 if APPLY_PERCENT_ON == "reduced8" else PERCENT_MAP_ORIGINAL

    # -------- PASS 1: counts --------
    totals = {}
    if APPLY_PERCENT_ON == "reduced8":
        for csv in csv_files:
            for chunk in pd.read_csv(os.path.join(DATASET_DIRECTORY, csv),
                                     usecols=['label'], chunksize=chunk_rows, low_memory=False):
                vc = chunk['label'].map(reduced_labels).value_counts(dropna=False)
                for cls, n in vc.items():
                    totals[cls] = totals.get(cls, 0) + int(n)
    else:
        for csv in csv_files:
            for chunk in pd.read_csv(os.path.join(DATASET_DIRECTORY, csv),
                                     usecols=['label'], chunksize=chunk_rows, low_memory=False):
                vc = chunk['label'].value_counts(dropna=False)
                for cls, n in vc.items():
                    totals[cls] = totals.get(cls, 0) + int(n)

    counts_series = pd.Series(totals)
    targets = _targets_from_percents(counts_series, percent_map, DEFAULT_PERCENT,
                                     MIN_PER_CLASS, MAX_PER_CLASS)
    if not targets:
        raise ValueError("All targets are zero — adjust your percent map(s).")

    # -------- PASS 2: stream + reservoir --------
    reservoirs = {c: [] for c in targets}
    seen = {c: 0 for c in targets}

    def process_chunk(chunk: pd.DataFrame):
        if APPLY_PERCENT_ON == "reduced8":
            sel_classes = chunk['label'].map(reduced_labels)
        else:
            sel_classes = chunk['label']

        for i, row in chunk.iterrows():
            cls = sel_classes.iloc[i]
            if cls not in targets:
                continue
            seen[cls] += 1
            k = seen[cls]
            tgt = targets[cls]
            bucket = reservoirs[cls]
            if len(bucket) < tgt:
                bucket.append(row)
            else:
                if random.random() < (tgt / k):
                    bucket[random.randrange(tgt)] = row

    # Stream all files and fill reservoirs (read full chunks—simpler, robust)
    for csv in csv_files:
        for chunk in pd.read_csv(os.path.join(DATASET_DIRECTORY, csv),
                                 chunksize=chunk_rows, low_memory=False):
            process_chunk(chunk)

    # Build sampled DataFrame
    sampled_raw = pd.concat(
        [pd.DataFrame(bucket) for bucket in reservoirs.values() if bucket],
        ignore_index=True
    )

    # Run transforms and write once
    write_helper(preprocess_block(sampled_raw), OUTPUT_PREFIX_GLOBAL, append=False)
    print("Done (global-accurate).")


# =========================
# ---- MAIN ---------------
# =========================

if __name__ == "__main__":
    # Gather CSVs
    csv_files = [k for k in os.listdir(DATASET_DIRECTORY) if k.endswith('.csv')]
    csv_files.sort()

    # ---- CHOOSE ONE MODE ----
    # 1) Per-file (simple):
    combine_csv(csv_files)

    # 2) Or comment the above and use Global-accurate (two-pass):
    # combine_csv_global(csv_files)
