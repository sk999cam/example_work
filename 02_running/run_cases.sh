#!/bin/bash

#take input from terminal
#usage: ./run_cases.sh <case_name> <poll_interval_seconds>
#CASES_ROOT is the directory on the cluster that holds the case folders
ca=$1
delay_time=$2
CASES_ROOT="${CASES_ROOT:-$HOME/cases}"

echo "!!-- Running: $ca --!!"

for inx in {1..15}
do
        started=0
        cd "$CASES_ROOT/$ca"
        cp flo2_1 flo2_1_backup
        cp nod2_1 nod2_1_backup
        echo !!"$dt" $jobid Copied flo2_1 and nod2_1 !!
        x="$(sbatch submit_FP_gnu)"


        jobid=$(echo "$x" | rev | cut -d' ' -f1 | rev)
        outfile="3DNS_$jobid.out"
        dt=$(date '+%d/%m/%Y %H:%M:%S')
        echo -----------------------------------------
        num=$(($inx))
        echo starting $num iteration
        echo !!"$dt" $jobid Submitted !!

        while [ $started -eq 0 ]
        do
                if [ -e $outfile ]; then
                   started=1
                   dt=$(date '+%d/%m/%Y %H:%M:%S')
                   echo "$dt" $jobid Started
                else
                   dt=$(date '+%d/%m/%Y %H:%M:%S')
                   echo "$dt" $jobid In Queue                            
                   sleep $delay_time
                fi
        done

        cycle=0
        potentially_failed=0
        while [ $started -eq 1 ]
        do
                s1=$( tail -n 1 3DNS_$jobid.out )
                s2="Note: The following floating-point exceptions are signalling: IEEE_DIVIDE_BY_ZERO"
                s3=$( tail -n 2 3DNS_$jobid.out )
                s4="Exit code: 1"

                if [ "$s1" == "$s2" ]; then
                        dt=$(date '+%d/%m/%Y %H:%M:%S')
                        echo "$dt" $jobid Finished
                        started=3

                elif [ "${s3:0:17}" == "$s4" ]; then
                        dt=$(date '+%d/%m/%Y %H:%M:%S')
                        echo "$dt" $jobid Failed
                        started=3

                else
                        cycle=$((cycle+1))
                        if [ $potentially_failed -eq 1 ]; then
                                # once flagged, always print Potentially Failed
                                dt=$(date '+%d/%m/%Y %H:%M:%S')
                                echo "$dt" $jobid Potentially Failed
                        elif (( cycle % 4 == 0 )); then
                                # every 4th cycle, check squeue
                                if ! squeue --me | grep -q "$jobid"; then
                                        potentially_failed=1
                                        dt=$(date '+%d/%m/%Y %H:%M:%S')
                                        echo "$dt" $jobid Potentially Failed
                                else
                                        dt=$(date '+%d/%m/%Y %H:%M:%S')
                                        lastline=$(tail -n 1 3DNS_$jobid.out)
                                        echo "$dt" $jobid "$lastline"
                                fi
                        else
                                dt=$(date '+%d/%m/%Y %H:%M:%S')
                                lastline=$(tail -n 1 3DNS_$jobid.out)
                                echo "$dt" $jobid "$lastline"

                        fi
                        sleep $delay_time
                fi
        done
done
