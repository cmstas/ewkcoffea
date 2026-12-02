# Helper for combining the output cards
set -e

tr2="r2"
tr3="r2425"
ttot="r2r3"


###### Combine categories within a year ######

for yr in $tr2 $tr3; do

    # Combine sub-categories within the main categories
    combineCards.py dc_${yr}_6l_2z.txt     dc_${yr}_6l_3z.txt     dc_${yr}_6l_other.txt                       > dc_${yr}_6l_comb.txt
    combineCards.py dc_${yr}_5l_photon.txt dc_${yr}_5l_trgobj.txt dc_${yr}_5l_isotrk.txt                      > dc_${yr}_5l_comb.txt
    combineCards.py dc_${yr}_4lbb_b1.txt   dc_${yr}_4lbb_b2.txt   dc_${yr}_4lbb_b3.txt                        > dc_${yr}_4lbb_comb.txt
    combineCards.py dc_${yr}_4lmet_b1.txt  dc_${yr}_4lmet_b2.txt  dc_${yr}_4lmet_b3.txt dc_${yr}_4lmet_b4.txt > dc_${yr}_4lmet_comb.txt

    # Combine across categories
    combineCards.py dc_${yr}_6l_comb.txt dc_${yr}_5l_comb.txt dc_${yr}_4lbb_comb.txt dc_${yr}_4lmet_comb.txt > dc_${yr}_all_comb.txt
    combineCards.py                                           dc_${yr}_4lbb_comb.txt dc_${yr}_4lmet_comb.txt > dc_${yr}_4l_comb.txt

done


###### Combine across years ######

combineCards.py dc_${tr2}_6l_3z.txt      dc_${tr3}_6l_3z.txt      > dc_${ttot}_6l_3z.txt
combineCards.py dc_${tr2}_6l_2z.txt      dc_${tr3}_6l_2z.txt      > dc_${ttot}_6l_2z.txt
combineCards.py dc_${tr2}_6l_other.txt   dc_${tr3}_6l_other.txt   > dc_${ttot}_6l_other.txt
combineCards.py dc_${tr2}_6l_comb.txt    dc_${tr3}_6l_comb.txt    > dc_${ttot}_6l_comb.txt

combineCards.py dc_${tr2}_5l_photon.txt  dc_${tr3}_5l_photon.txt  > dc_${ttot}_5l_photon.txt
combineCards.py dc_${tr2}_5l_trgobj.txt  dc_${tr3}_5l_trgobj.txt  > dc_${ttot}_5l_trgobj.txt
combineCards.py dc_${tr2}_5l_isotrk.txt  dc_${tr3}_5l_isotrk.txt  > dc_${ttot}_5l_isotrk.txt
combineCards.py dc_${tr2}_5l_comb.txt    dc_${tr3}_5l_comb.txt    > dc_${ttot}_5l_comb.txt

combineCards.py dc_${tr2}_4lbb_comb.txt  dc_${tr3}_4lbb_comb.txt  > dc_${ttot}_4lbb_comb.txt
combineCards.py dc_${tr2}_4lmet_comb.txt dc_${tr3}_4lmet_comb.txt > dc_${ttot}_4lmet_comb.txt
combineCards.py dc_${tr2}_4l_comb.txt    dc_${tr3}_4l_comb.txt    > dc_${ttot}_4l_comb.txt

combineCards.py dc_${tr2}_all_comb.txt   dc_${tr3}_all_comb.txt   > dc_${ttot}_all_comb.txt




