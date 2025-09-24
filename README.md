# Why Does This Project Exist And How Is it Organized?
- This project has been designed for the analysis of **ATeam1.03** live imaging data in presynaptic structures.

- Using *Dynamic_Bouton_Tracking_and_Analysis.ijm*, presynaptic structures can be identified and **tracked**.
    - This ImageJ macro mainly yields a stack of customized masks for each structure.
    - Instead of using fixed ROIs for all frames, customized ROIs are generated for each structure and time frame and bound in a mask image stack. Therefore, in this project, the term track is used rather than ROI.

- The customized mask stack serves for extracting ATeam1.03 signals from background subtracted hyperstacks obtained from raw data. The extraction is based on the python script *Track_Data_Extractor.py*.

- Using *main.py*, further steps such as plotting and analyses are prepared.

- A more detailed summary and deep dive into each dataset can be realized with the dash app *interactive_dashboard.py*.

![track_118 0](https://github.com/user-attachments/assets/632d891e-c8bc-48b2-ad87-6062f35550a3) ![track_14 0](https://github.com/user-attachments/assets/70324ff2-8313-4d44-8a15-5bae474a5afb)








# Manual: From Raw czi Files to Dash And More
## Identification and tracking of presynaptic boutons
1. Paste czi-files of interest into "...\\Raw_Data\\stacks". Per experiment, you need a czi file for the raw data as well as a czi file for the mRuby-based presynaptic marker image.

2. Run *Dynamic_Bouton_Tracking_and_Analysis.ijm* and follow the instructions. Do not close windwows yourself before running the macro has finished!

3. Results will appear in "Raw_Data/Stacks".

4. Directly after running the ImageJ macro, run the python script *Track_Data_Extractor.py*. This script will use the ImageJ outputs, namely the custom mask stack *FinalROIs_Labeled.tif* and the background subtracted imaging data *BackSub_stack_for_analysis.tif* for extracting the signal intensities of both channels, CFP and FRET, for each track and frame. 

## Processing, plotting and deep dive into the data
5.  Store the output in the Extracted_Data folder of ...\\Data Repository\\"experiment name"\\Extracted_Data. 

6. Paste all result csv files from the extracted data into ...\\CSV_Input.
    A) If you analyse an experiment for the first time, enter the corresponding timepoints for treatments and stimulations. In this case, you can process one experiment at once.
    B) If you run the analysis again, there is no need for entering treatment time points,
        as long as ...\\Data Repository\\"experiment name"\\Plots_And_NormalizedData contains the treatment table csv. In this case, you can batch process multiple experiments of the same type (e.g. AOA experiments in boutons).

7. Results of this analysis are saved in ...\\Data Repository\\"experiment name"\\Plots_And_NormalizedData. Be aware that pre-existing plots etc. will be overwritten.

8. For the **dashboard**: Paste any of the csv files containing ratio signals of the experiment of interest (you will find these files in ...\\Data Repository\\"experiment name"\\Plots_And_NormalizedData) to ...\\CSV_Input. Run "Code\\interactive_dashboard.py" and open the server address shown in the Python console.

# Required folder structure
project/\n
  assets/\n
  Code/\n
  CSV_Input/\n
  Data_Repository/\n
    experiment_id/   (e.g. AOA_Boutons)\n
      Extracted_Data/\n
      Plots_And_NormalizedData/\n
      stacks/\n
      times/\n
  Raw_Data/\n
    stacks/\n
