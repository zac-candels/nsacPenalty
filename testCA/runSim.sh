#!/bin/bash

# Path to your dune-env activation script
DUNE_ENV_PATH="$HOME/dune-env/bin/activate"

# Fixed penalty parameter (adjust as needed)
PENALTY_PARAM="1.0"

# Check if the dune-env activation script exists
if [[ ! -f "$DUNE_ENV_PATH" ]]; then
    echo "Error: dune-env activation script not found at $DUNE_ENV_PATH"
    echo "Please ensure the path is correct or update the script."
    exit 1
fi

# Iterate over each CA* directory and submit jobs in parallel
for dir in CA*; do
    if [[ -d "$dir" ]]; then
        # Extract thetaDeg from directory name (e.g., CA105 → 105)
        theta_deg=$(echo "$dir" | sed 's/CA//')

        # Define output file path
        output_file="${dir}/output.txt"

        # Submit the job to run in parallel
        echo "Submitting job for ${dir} (thetaDeg=${theta_deg})..."

        # Use xargs to run in parallel (adjust -P to control the number of parallel jobs)
        echo "source $DUNE_ENV_PATH && python3 ns_allen_cahn_penalty.py --penaltyParameter $PENALTY_PARAM --thetaDeg $theta_deg > $output_file 2>&1 && deactivate" | \
        xargs -I {} -P 0 bash -c "{}"

        # Confirm submission
        echo "Job submitted for ${dir}"
    fi
done

echo "All jobs submitted for parallel execution."
