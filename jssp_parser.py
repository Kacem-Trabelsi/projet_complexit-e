"""
JSSP Instance Parser — Universal for all team members
Parses Taillard benchmark format (.txt files)
"""


def parse_instance(filepath):
    """
    Parse a Taillard-format JSSP instance file.
    
    Args:
        filepath: Path to the instance file (e.g., 'ta01.txt')
    
    Returns:
        n_jobs: Number of jobs
        n_machines: Number of machines
        jobs: List of jobs, where each job is a list of (machine_id, processing_time) tuples
    
    Example:
        n_jobs, n_machines, jobs = parse_instance('ta01.txt')
        # jobs[0] = [(6, 94), (12, 66), (4, 10), ...] 
        # means Job 0 first goes to Machine 6 for 94 time units, then Machine 12 for 66, etc.
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    # Remove empty lines and strip whitespace
    lines = [line.strip() for line in lines if line.strip()]

    # First line: number of jobs and machines
    first_line = lines[0].split()
    n_jobs = int(first_line[0])
    n_machines = int(first_line[1])

    jobs = []
    for i in range(1, n_jobs + 1):
        values = list(map(int, lines[i].split()))
        operations = []
        for j in range(0, len(values), 2):
            machine_id = values[j]
            processing_time = values[j + 1]
            operations.append((machine_id, processing_time))
        jobs.append(operations)

    # Validate
    assert len(jobs) == n_jobs, f"Expected {n_jobs} jobs, got {len(jobs)}"
    for idx, job in enumerate(jobs):
        assert len(job) == n_machines, f"Job {idx}: expected {n_machines} operations, got {len(job)}"

    return n_jobs, n_machines, jobs


if __name__ == "__main__":
    import sys
    filepath = sys.argv[1] if len(sys.argv) > 1 else "ta01.txt"
    n_jobs, n_machines, jobs = parse_instance(filepath)
    print(f"Instance: {filepath}")
    print(f"  Jobs: {n_jobs}, Machines: {n_machines}")
    print(f"  Job 0 operations: {jobs[0]}")
    print(f"  Job {n_jobs-1} operations: {jobs[-1]}")
