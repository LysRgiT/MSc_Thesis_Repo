

// Reset ROI manager
roiManager("reset");


function main() {
    mainFile = File.openDialog("Select the stack.");
    markerFile = File.openDialog("Select the mRuby marker.");
   	stackName = File.getName(mainFile);
   	replace(stackName, ".tif", ""); 
    replace(stackName, ".czi", "");
	
	print("##### \nAnalysis of " + stackName + "." 
	+ "\n \nDate and time: ");
	
	getDateAndTime(year, month, dayOfWeek, dayOfMonth, hour, minute, second, msec);
	print(dayOfMonth + "." + month + "." + year + " | " + hour + ":" + minute + ":" + second);
	print("_____");
	// Path of the macro's folder
	macroDir = getDirectory("current");

	// Generate a folder for saving files, if needed
	print("Generating a folder for saving results. ");
	print("_____");
	saveFolder = macroDir + "/out_" + stackName;
	
	if (!File.exists(saveFolder)) {
	    File.makeDirectory(saveFolder);
	    print("Folder created: " + saveFolder);
	} else {
	    print("Folder already exists: " + saveFolder);
		}

    tableTitle = "Background_Means";
	tablePath = saveFolder + "/" + tableTitle + ".csv";
	
	
	do {

    	Dialog.create("Sigma values for Difference of Gaussian (DoG)");
		Dialog.addMessage("Please enter the sigma values of both Gaussian filters for generating a DoG image. Sigma 1 should be larger than Sigma 2.");
		Dialog.addNumber("Sigma 1:", 1.8);
		Dialog.addNumber("Sigma 2:", 1.0);
		Dialog.show();

		sigma1 = Dialog.getNumber();
		sigma2 = Dialog.getNumber();
	
		print("Selected sigmas: Sigma 1 = " + sigma1 + ". Sigma 2 = " + sigma2 + ".");
    	
    	// Load frame 1 of the file of interest
    	run("Bio-Formats Importer", 
    	    "open=[" + mainFile + "] autoscale color_mode=Default view=Hyperstack stack_order=XYCZT timepoints=1");
		rename("raw");
		
		dims = Stack.getDimensions(width, height, channels, slices, frames);
		nFrames = frames;
		
		File.delete(tablePath);
		Table.create(tableTitle);
	    // === CFP ===
    	selectWindow("raw");
    	run("Duplicate...", "duplicate channels=1");
    	rename("CFP");
    	
    	getBackground("CFP", 1);
    	
    	// === FRET ===
    	selectWindow("raw");
    	run("Duplicate...", "duplicate channels=2");
    	rename("FRET");
    	
    	getBackground("FRET", 1);
    	
    	selectWindow(tableTitle);
    	saveAs("Results", tablePath);
    	close("tableTitle");
    	backgroundSubtraction("CFP", 1, true, false);
    	backgroundSubtraction("FRET", 1, true, false);
    	
    	close("raw");
    	close("tableTitle");
    	// === Generate the sum of CFP & FRET ===
    	imageCalculator("add create 16-bit", "FRET", "CFP");
    	rename("Combined_Ch");
    	run("Duplicate...", "title=comb2");
    	save(saveFolder + "/combinedCFP_FRET.tif");
    	close("comb2");
    	
    	// === Generate the DoG image ===
    	applyDoG("Combined_Ch", sigma1, sigma2); // sigma1 > sigma2
 		run("Duplicate...", "name=DoG_dupl");
 		save(saveFolder + "/DoG_of_Timeframe1_sigma1_" + sigma1 + "sigma2_"+ sigma2 + ".tif");
 		close();
 		
    	// === Checkpoint for DoG ===
    	selectWindow("CFP");
    	run("Enhance Contrast", "saturated=0.35 normalize");
		run("Cyan");
		run("RGB Color");
	
    	selectWindow("FRET");
    	run("Enhance Contrast", "saturated=0.35 normalize");
		run("Yellow");
		run("RGB Color");
	
    	selectWindow("Combined_Ch");
    	run("Enhance Contrast", "saturated=0.35 normalize");
		run("Green");
		run("RGB Color");

    	selectWindow("DoG");
    	run("Enhance Contrast", "saturated=0.35 normalize");
		run("Grays");
		run("RGB Color");

		selectWindow("CFP"); rename("01 - CFP");
		selectWindow("FRET"); rename("02 - FRET");
		selectWindow("Combined_Ch"); rename("03 - Addition");
		selectWindow("DoG"); rename("04 - DoG");

    	// Combine images in a single stack
   		run("Images to Stack", "name=CheckpointStack title=[] use");

    	// Generate the checkpoint image
    	run("Make Montage...", "columns=2 rows=1 scale=1 label");
    	rename("Checkpoint DoG");
    	close("CheckpointStack");

    	// === Add overlay with instructions ===
    	selectWindow("Checkpoint DoG");
    	waitForUser("Please inspect the 'Checkpoint DoG' image.\nClick OK to continue.");
		
    	// === Ask if the user wants to refine the sigma values ===
    	Dialog.create("Sigma Refinement");
    	Dialog.addMessage("Do you want to refine Sigma 1 and/or Sigma 2?");
   	 	Dialog.addChoice("Response: ", newArray("Yes", "No, continue."), "Yes");
   	 	Dialog.show();

    	response = Dialog.getChoice();
    	print("Response: " + response);

    	close(); 
    	close("01 - CFP");
    	close("02 - FRET");

	} while (response == "Yes"); 
	
	print("Checkpoint passed. Continue analysis.");
	
	// === Continue with opening the marker image.===
	run("Bio-Formats Importer", 
    	    "open=[" + markerFile + "] autoscale color_mode=Default view=Hyperstack stack_order=XYCZT timepoints=1");
		
	rename("markerImage");
	
	// Filter marker image
	run("Gaussian Blur...", "sigma=" + sigma2);
    	
	// === DoG of Marker ===
	// applyDoG("markerImage", sigma1, sigma2);
	// rename("markerDoG");

	// Open the corresponding DoG image of frame 1 and CFP + FRET
	open(saveFolder + "/DoG_of_Timeframe1_sigma1_" + sigma1 + "sigma2_"+ sigma2 + ".tif");
	rename("DoG");
	
	open(saveFolder + "/combinedCFP_FRET.tif");
	rename("comb2");
	run("Enhance Contrast", "saturated=0.35 normalize");
	imageCalculator("add create 16-bit", "DoG", "comb2");
	rename("DoG_Comb");
	
	// == Merge both channels ==
	selectWindow("markerImage");
	run("Enhance Contrast", "saturated=2 normalize");
	run("Red");
	selectWindow("DoG_Comb");
	run("Enhance Contrast", "saturated=0.35 normalize");
	run("Green");
	run("Images to Stack", "name=ColocalizationDoGAndMarker title=[]");

	Stack.setChannel(1);
	Stack.setChannel(2);
	run("Make Composite");
	rename("Composite");
	
	// === ROIs ===
	roiManager("reset");
	roiManager("Show All");
	waitForUser("Please draw rough ROIs on the Composite image and add them to the ROI Manager.\nClick OK to proceed.");

	// Prepare final mask canvas
	width = getWidth();
	height = getHeight();
	newImage("FinalMask", "8-bit black", width, height, 1);

	// ---- Step 4: Loop over each ROI ----
	n = roiManager("count");
	print("Processing", n, "ROIs...");
	
	// Open the corresponding DoG image of frame 1 and CFP + FRET
	open(saveFolder + "/DoG_of_Timeframe1_sigma1_" + sigma1 + "sigma2_"+ sigma2 + ".tif");
	rename("DoG_reload");
	
	for (i = 0; i < n; i++) {

    	// ---- 4a: Extract DoG image content under the current ROI ----
   	 	selectWindow("DoG_reload");
    	roiManager("select", i);
    	run("Duplicate...", "title=ROI_DoG_Extract");

    	// ---- 4b: Segment the fine mask from the DoG ROI ----
    	selectWindow("ROI_DoG_Extract");
    	setAutoThreshold("Internodes"); 
    	setOption("BlackBackground", true);
    	run("Convert to Mask");
    	run("8-bit");

    	// ---- 4c: Transfer the fine mask into a full-size blank canvas ----
    	newImage("TempFullSize", "8-bit black", width, height, 1);

	    selectWindow("ROI_DoG_Extract");
    	run("Select All");
    	run("Copy");

    	selectWindow("TempFullSize");
    	roiManager("select", i); // same ROI position
    	run("Paste");

    	// ---- 4d: Combine with the global mask using OR ----
    	imageCalculator("OR create", "FinalMask", "TempFullSize");
		selectWindow("Result of FinalMask");
		rename("FinalMask_New");

		// Replace the old FinalMask
		selectWindow("FinalMask");
		close();
		selectWindow("FinalMask_New");
		rename("FinalMask");

    	// ---- 4e: Cleanup ----
    	close("ROI_DoG_Extract");
    	close("TempFullSize");
	}

	// ---- Step 5: Show final mask ----
	close("Composite");
	selectWindow("FinalMask");
	save(saveFolder + "/SelectedBoutons_Mask.tif");
	print("Done. Bouton mask is ready.");
	
// ===Subsequent frames: ROI selection ===
	followingFrameMasks(mainFile, sigma1, sigma2);


// === Dynamic tracking of reference objects (frame 1) in all other frames === 
	selectWindow("BinaryStack");
	maskID = getImageID();
	width = getWidth();
	height = getHeight();
	nFrames = nSlices;

	// === Result ===
	newImage("TrackedMasks", "8-bit black", width, height, nFrames);
	close("TrackedMasks");
	close("FinalMask-1");
	close("FinalMask");
	close("Trackedmasks");
	
	selectWindow("DoGStackMedian");
	save(saveFolder + "/DoGStackMedian.tif");
	close("DoGStackMedian");
	
	selectWindow("DoGStack");
	save(saveFolder + "/DoGStack.tif");
	close("DoGStack");
// === Run TrackMate tracking of reference objects, as selected in frame 1. Then, extract mean pixel values for each ROI.=== 
	
	//selectedObjectTracker(); // This function was used in an older version of this script.
	openTM();
	
	waitForUser("Please follow the workflow of TrackMate to generate tracks and ROIs."
				+ "\n \n-Select Mask detector and LAP tracking without specifying a quality threshold."
				+ "\n-Allow gap closing. Do not allow splitting or merging of tracks."
				+ "\n-Filter tracks starting in frame 1 (i.e. the verifyer mask of your selected boutons of interest)."
				+ "\n-Open the track table and select all tracks of interest."
				+ "\n-Last window: Run spot auto-naming with \"Append 'a','b' for each branch and increment spot index\"."
				+ "\n-Run 'Expot spots to IJ ROIs'. Include selected tracks only."
				+ "\n-Export label images. Only spots in tracks. Label ID = Track ID."
				+ "\n \n**After following all steps: Click OK to continue.**");
	close("BinaryStack");
	
	selectWindow("LblImg_BinaryStack");
	save(saveFolder + "/FinalROIs_Labeled.tif");
	close("LblImg_BinaryStack");
	
	extractImagingData("allFrames");
	
	selectWindow("Log");
	saveAs("Text", saveFolder + "/log");
}

// ##############################################################################
// ########### FUNCTIONS #####################
// ##############################################################################


// ##############################################################################
function getBackground(title, frame) {
	

    print("→ Background of: " + title + ", Frame " + frame);

    // Channel
    if (indexOf(title, "FRET") >= 0) {
        channel = "FRET";
    } else {
        channel = "CFP";
    }

    // Generate background mask
    selectWindow(title);
    run("16-bit");
    run("Duplicate...", "title=Maske");
    selectWindow("Maske");
    setAutoThreshold("Huang");
    run("Convert to Mask");
    //run("Invert");
    run("Create Selection");
    selectWindow(title);
    run("Restore Selection");

    // Extract mean and std
    getStatistics(area, mean, min, max, std, histogram);
    print(" Mean: " + mean + ", Std: " + std);

    // Append rows
    selectWindow(tableTitle);
    row = Table.size();
    Table.set("Frame", row, frame);
    Table.set("Channel", row, channel);
    Table.set("Mean", row, mean);
    Table.set("StdDev", row, std);

    // clean up
    run("Select None");
    close("Maske");
    
}
	
// ##############################################################################
// Not in use for all frames.
// === Subtraction of the background mean ===
function backgroundSubtraction(title, frame, forMasks, newMean) {
    
		
    print("Running Background Subtraction. \n_____");
    
    selectWindow(title);
	if (indexOf(title, "FRET") >= 0) {
	    	column = "FRET";
	    } else {column = "CFP";}
	    
	if (newMean == false){    
		Table.open(saveFolder + "/Background_Means.csv");
		mean = Table.get(column, frame-1);
		} else {mean = newMean;}

	print("Subtracted " + mean + " from " + title);
	
	// Subtract the mean background signal from the input image
	if (forMasks){
    	selectWindow(title);
    	Stack.setFrame(frame);
    	run("Subtract...", "value=" + mean*1.5);
    	
	
	}else{
		selectWindow(title);
		Stack.setFrame(frame);
		run("Subtract...", "value=" + mean);
    	
		}
		
	close("Background_Means.csv");
	
}
	
// ##############################################################################

function applyDoG(title, sigma1, sigma2) {
    if (!is("Batch Mode")){
		setBatchMode(true);
		}
		
	print("Generating Difference of Mean (DoG). \n_____");
	
    selectWindow(title);
	
    // Fine-scale DoG (targeting boutons)
    run("Duplicate...", "title=blur1_fine");
   	run("Gaussian Blur...", "sigma=" + sigma2*0.5);
    
    run("Duplicate...", "title=blur2_fine");
	run("Gaussian Blur...", "sigma=" + sigma2*0.5);
	
    selectWindow("blur1_fine");
    run("Gaussian Blur...", "sigma=" + sigma1);
    
    selectWindow("blur2_fine");
    run("Gaussian Blur...", "sigma=" + sigma2);

    imageCalculator("Subtract create", "blur2_fine", "blur1_fine");
    rename("DoG");
    //rename("DoG_fine");
    close("blur1_fine");
    close("blur2_fine");

    // Coarse-scale DoG (background structures)
    //coarseSigma1 = sigma1 * 2;
    //coarseSigma2 = sigma2 * 2;

    //run("Duplicate...", "title=blur1_coarse");
    //run("Duplicate...", "title=blur2_coarse");

    //selectWindow("blur1_coarse");
    //run("Gaussian Blur...", "sigma=" + coarseSigma1);
    //selectWindow("blur2_coarse");
    //run("Gaussian Blur...", "sigma=" + coarseSigma2);

    //imageCalculator("Subtract create", "blur2_coarse", "blur1_coarse");
    //rename("DoG_coarse");

    //close("blur1_coarse");
    //close("blur2_coarse");

    // Final DoDoG = fine - coarse
    //imageCalculator("Subtract create", "DoG_fine", "DoG_coarse");
    //rename("DoG");
   
    //close("DoG_fine");
    //close("DoG_coarse");
   
   
   print("Enhancing Local Contrast (CLAHE) & Appyling Tubeness Filter. \n_____");
   // === CLAHE & Tubeness subtraction === 
   selectWindow("DoG");
   run("Enhance Local Contrast (CLAHE)", "blocksize=15 histogram=256 maximum=4.4 mask=*None*"); // Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. Graphics gems, 474-485.
   run("Duplicate...", "title=tubes");
   selectWindow("tubes");
   run("Tubeness", "sigma=3.75"); // Sato, Y., Nakajima, S., Shiraga, N., Atsumi, H., Yoshida, S., Koller, T., … Kikinis, R. (1998). Three-dimensional multi-scale line filter for segmentation and visualization of curvilinear structures in medical images. Medical Image Analysis, 2(2), 143–168. doi:10.1016/s1361-8415(98)80009-1
   rename("prelimResult");
   run("Gaussian Blur...", "sigma=" + sigma2);
   run("Multiply...", "value=4");
   imageCalculator("Subtract create", "DoG", "prelimResult");
   rename("cleanDoG");
   close("DoG");
   
   
   selectWindow("cleanDoG");
   rename("DoG");
   close("prelimResult");
   close("tubes");
   selectWindow("DoG");
   run("Multiply...", "value=2.500");
   setBatchMode(false);
}

// ##############################################################################

function followingFrameMasks(mainFile, sigma1, sigma2) {
    

    // Load full stack (only once)
    run("Bio-Formats Importer", 
        "open=[" + mainFile + "] autoscale color_mode=Default view=Hyperstack stack_order=XYCZT");
	rename("allFrames");
    getDimensions(width, height, channels, slices, frames);
    print("Frames: " + frames + " | Channels: " + channels);

    if (channels < 2) {
        print("❌ Error: Not enough channels.");
        return;
    }

	
 	// === Create DoG stack === 
    newImage("DoGStack", "16-bit black", width, height, frames);
    
    //tableTitle = "Background_Means";
	//tablePath = saveFolder + "/" + tableTitle + ".csv";
	File.delete(tablePath);
	Table.create(tableTitle);
    // Loop over each frame
    for (t = 1; t <= frames; t++) {
        print("Extracting background statistics for frame " + t + ".");

        // === Load specific frame ===
        selectWindow("allFrames");
        run("Make Substack...", "frames=" + t);
        rename("Frame" + t);
        
        // === CFP ===
        selectWindow("Frame" + t);
        run("Duplicate...", "duplicate channels=1");
    	rename("Frame" + t + "CFP");
    	getBackground("Frame" + t + "CFP", t);
    	
        // === FRET ===
        selectWindow("Frame" + t);
        run("Duplicate...", "duplicate channels=2");
    	rename("Frame" + t + "FRET");
    	getBackground("Frame" + t + "FRET", t);


		// Clean up
		close("Frame" + t + "CFP");
        close("Frame" + t + "FRET");
        close("Combined_temp");
        close("DoG");
        close("Frame" + t);
    }
    
    selectWindow(tableTitle);
    saveAs("Results", tablePath);
    
    
    setBatchMode(true);
    for (t = 1; t <= frames; t++) {
    	
    	// === Load specific frame===
        selectWindow("allFrames");
        run("Make Substack...", "frames=" + t);
        rename("Frame" + t);
        
        // === CFP ===
        selectWindow("Frame" + t);
        run("Duplicate...", "duplicate channels=1");
    	rename("Frame" + t + "CFP");
    	backgroundSubtraction("Frame" + t + "CFP", t, true, false);
    	// === FRET ===
        selectWindow("Frame" + t);
        run("Duplicate...", "duplicate channels=2");
    	rename("Frame" + t + "FRET");
    	backgroundSubtraction("Frame" + t + "FRET", t, true, false);
    	
        // === Add CFP + FRET ===
        imageCalculator("add create 16-bit", "Frame" + t + "FRET", "Frame" + t + "CFP");
        rename("Combined_temp");

        // === Apply DoG filter ===
        applyDoG("Combined_temp", sigma1, sigma2); // output: DoG
		selectWindow("DoG");
        run("Select All");
        run("Copy");
		selectWindow("DoGStack");
		setSlice(t);
		run("Paste");
		
		// Clean up
		close("Frame" + t + "CFP");
        close("Frame" + t + "FRET");
        close("Combined_temp");
        close("DoG");
        close("Frame" + t);

    }
    
    selectWindow("DoGStack");
	save(saveFolder + "/DoGStack.tif");
	
	// === Apply temporal median === 
	temporalMedian("DoGStack");
	rename("DoGStackMedian");
	
	selectWindow("DoGStackMedian");
	for (t = 2; t <= frames; t++) {
		setSlice(t);
		run("Enhance Contrast", "saturated=0.35 normalize");
	}
	
	save(saveFolder + "/DoGStackMedian.tif");
    
    // === Create final mask stack ===
    newImage("FinalMaskStack", "8-bit black", width, height, frames);
	
	setBatchMode(false);
	// Specification of local thresholding parameter
    Dialog.create("Local thresholding parameters.");
	Dialog.addMessage("Specify the radius of the bernsen thresholding kernel and define the contrast threshold.");
	Dialog.addNumber("Kernel radius (circular):", 35);
	Dialog.addNumber("Contrast threshold:", 15);
	Dialog.show();

	bernRad = Dialog.getNumber();
	bernPar1 = Dialog.getNumber();
	
	print("_____");
	print("\nLocal Bernsen Thresholding: Kernel radius = " 
	+ bernRad +". Contrast Threshold = " + bernPar1 +  ". \n_____");

	if (!is("Batch Mode")){
		setBatchMode(true);
		}

	// Loop over each frame (despite 1, as this frame will be specified below)
    for (t = 2; t <= frames; t++) {
        print("Thresholding: Processing frame " + t + ".");
        
        // === Threshold → mask ===
        selectWindow("DoGStackMedian");
        run("Make Substack...", "frames=" + t);
        rename("frame_" + t);
        run("8-bit");
        run("Auto Local Threshold", "method=Bernsen radius=bernRad parameter_1=bernPar1 parameter_2=0 black");
        
        //setAutoThreshold("Bernsen dark");
        //setOption("BlackBackground", true);
        run("Convert to Mask");

        // === Insert mask into corresponding slice of FinalMaskStack ===
        selectWindow("frame_" + t);
        run("Select All");
        run("Copy");
		
		selectWindow("FinalMaskStack");
        Stack.setSlice(t);
        run("Paste");
        
		// === Cleanup ===
        close("frame_" + t);

        
    }

    // Show result
    print("Mask stack done.");
    
    // === Merge the verification mask (t=1) with the stack. ===
    // Thereby, the fist frame of the binary stack will be replaced by the verification mask.
    open(saveFolder + "/SelectedBoutons_Mask.tif");
	rename("FinalMask");
    
    selectWindow("FinalMask");
    run("Duplicate...", "name=VerificationMask");
    run("Select All");
    run("Copy");
    
    selectWindow("FinalMaskStack");
    Stack.setSlice(1);
    run("Paste");
	run("Select None");
	
	selectWindow("FinalMaskStack");
	rename("BinaryStack");
	//run("Dilate", "stack"); // Dilate masks to be less restrictive than thresholding alone.
	save(saveFolder + "/BinaryStack_preTracking.tif");
	
	setBatchMode(false);
}


// ##############################################################################

// === Function for preparing mask frames prior to dynamic tracking ===
function prepareSliceAsBinary(frame) {
    selectImage(maskID);
    setSlice(frame);
    run("Duplicate...", "title=tmp_slice");
    selectWindow("tmp_slice");
    setThreshold(1, 255);
    setOption("BlackBackground", true);
    run("Convert to Mask");
}


// ##############################################################################
// CURRENTLY INACTIVE AND REPLACED BY TrackMate.

function selectedObjectTracker() {
	// === Initialize with frame 1 ===
	prepareSliceAsBinary(1);
	roiManager("Reset");
	run("Clear Results");
	run("Analyze Particles...", "add");

	nObjects = roiManager("count");
	refX = newArray(nObjects);
	refY = newArray(nObjects);
	
	for (i = 0; i < nObjects; i++) {
   		refX[i] = getResult("X", i);
    	refY[i] = getResult("Y", i);

    	// Objekt-ID in Ergebnisbild schreiben
    	selectWindow("TrackedMasks");
    	setSlice(1);
    	roiManager("select", i);
    	run("Fill", "value=" + (i + 1));
	}
	
	selectWindow("tmp_slice");
	close();
	
	// === Dynamic tracking in following frames ===
	//(reference for distances will be updated to be objects in t-1 for frame t)
	for (frame = 2; frame <= nFrames; frame++) {
    	prepareSliceAsBinary(frame);
    	roiManager("Reset");
    	run("Clear Results");
    	run("Analyze Particles...", "add");
    	
    	nCurr = roiManager("count");
    	currX = newArray(nCurr);
    	currY = newArray(nCurr);
    	for (j = 0; j < nCurr; j++) {
    	    currX[j] = getResult("X", j);
    	    currY[j] = getResult("Y", j);
    	}
	
	    // === Find the closest object in t for each reference object in t-1. ===
	    used = newArray(nCurr); // Highlight used objects for not using objects multiple times.
	    for (i = 0; i < nObjects; i++) {
	        minDist = 1e6;
	        bestMatch = -1;
	        x0 = refX[i];
	        y0 = refY[i];
	
	        for (j = 0; j < nCurr; j++) {
	            if (used[j]) continue;
	            dx = currX[j] - x0;
	            dy = currY[j] - y0;
	            dist = sqrt(dx * dx + dy * dy);
	            if (dist < minDist) {
	                minDist = dist;
	                bestMatch = j;
	            }	
        	}	
	
	        if (bestMatch != -1) {
	            used[bestMatch] = true;
	
	            // Use pixel values as tracking ID
	            selectWindow("TrackedMasks");
	            setSlice(frame);
	            roiManager("select", bestMatch);
	            run("Fill", "value=" + (i + 1));
	
	            // Update reference objects (centriod coordinates)
	            refX[i] = currX[bestMatch];
	            refY[i] = currY[bestMatch];
	        }
	    }
	
	    selectWindow("tmp_slice");
	    close();
	}
	
	selectWindow("TrackedMasks");
	setOption("BlackBackground", true);
	run("Convert to Mask", "background=Dark calculate black");
	print("Dynamic tracking completed.");
}
// ##############################################################################

// === Temporal Median Filter ===
function temporalMedian(inputStack) {
	if (!is("Batch Mode")){
		setBatchMode(true);
		}

	is("Batch Mode");
    // Activate the input stack and get dimensions
    selectWindow(inputStack);
    stackSize = nSlices;
    width = getWidth();
    height = getHeight();

    // Create empty output stack
    newImage("MedianFiltered", "16-bit black", width, height, stackSize);

    for (i = 0; i < stackSize; i++) {
        print("\n_____ \nGenerating temporal median of " + inputStack + ". Processing slice " + (i + 1) + " of " + stackSize + ".");

        // Current frame
        selectWindow(inputStack);
        setSlice(i + 1);
        run("Duplicate...", "title=current_" + i);

        // Previous frames (or duplicate current if first)
        if (i == 0) {
            selectWindow(inputStack);
            run("Duplicate...", "title=prev_" + i);
            run("Duplicate...", "title=prev_2_" + i);
        } else {
        	if (i == 1) {
        		selectWindow(inputStack);
            	setSlice(i);
        		run("Duplicate...", "title=prev_2_" + i);
        		
        		selectWindow(inputStack);
            	setSlice(i + 1);
        		run("Duplicate...", "title=prev_" + i);
        		
        	} else {
        		selectWindow(inputStack);
            	setSlice(i-1);
        		run("Duplicate...", "title=prev_2_" + i);
        		
        		selectWindow(inputStack);
            	setSlice(i);
        		run("Duplicate...", "title=prev_" + i);
        		}
        }
        
        // Next frames
        if (i == stackSize - 1) {
            selectWindow(inputStack);
            setSlice(i + 1);
            run("Duplicate...", "title=next_" + i);
            run("Duplicate...", "title=next_2_" + i);
            
        } else {
        	if (i == stackSize - 2) {
        		selectWindow(inputStack);
            	setSlice(i + 2);
            	run("Duplicate...", "title=next_2_" + i);
            	
            	selectWindow(inputStack);
            	setSlice(i + 1);
            	run("Duplicate...", "title=next_" + i);
            	
        		} else {
        			selectWindow(inputStack);
            		setSlice(i + 3);
            		run("Duplicate...", "title=next_2_" + i);
            		
            		selectWindow(inputStack);
            		setSlice(i + 2);
            		run("Duplicate...", "title=next_" + i);
            	
        			}
        }

        // Create temporary stack 
        selectWindow("prev_" + i);
        selectWindow("prev_2_" + i);
        selectWindow("current_" + i);
        selectWindow("next_" + i);
        selectWindow("next_2_" + i);
        run("Images to Stack", "name=temp_stack_" + i + " title=[] use");

        // Apply median projection
        selectWindow("temp_stack_" + i);
        run("Z Project...", "projection=[Median]");
        rename("median_proj_" + i);

        // Copy result into final output stack
        selectWindow("MedianFiltered");
        setSlice(i + 1);
        selectWindow("median_proj_" + i);
        run("Copy");
        selectWindow("MedianFiltered");
        run("Paste");

        // Cleanup intermediate images
        close("prev_" + i);
        close("prev_2_" + i);
        close("current_" + i);
        close("next_" + i);
        close("next_2_" + i);
        close("temp_stack_" + i);
        close("median_proj_" + i);
    }

    selectWindow("MedianFiltered");
    print("Temporal median filter applied.");
    setBatchMode(false);
}


// ##############################################################################
function openTM(){
	print("\n___ \nTrackMate...");
 	roiManager("reset");
	selectWindow("BinaryStack");
	run("Close-");
	run("TrackMate");
 }

// ##############################################################################
function extractImagingData(input) { 
	run_extraction_here = false;
	setBatchMode(true);
	print("___ \n___");
	print("Preparing data extraction...");
	
	selectWindow(input);	
	rename("stack");
	
	// Ask for RB background subtraction
	answer = getBoolean("Should the background be subtracted using a rolling ball paradigm? \nElse, the backgrounds need to be corrected later on...");
	if (answer){
		selectWindow("stack");
		run("Subtract Background...", "rolling=30 stack");
		rename("stack");
		saveAs("Tiff", saveFolder + "/BackSub_stack_for_analysis.tif");

		
	}
	
	// Data extraction is much faster in the python extraction file
	
	run("Clear Results");
	
	roiCount = roiManager("count");
	row = 0;
	if (run_extraction_here){
		// Analyse each ROI 
		for (i = 0; i < roiCount; i++) {
		    roiName = call("ij.plugin.frame.RoiManager.getName", i);  
		    roiName = replace(roiName, "Track_", "");
		    splitVals = split(roiName, "\\.");
		    if (lengthOf(splitVals) != 2) {
		        print("Error. ROI name not recognized:" + roiName);
		        continue;
		    }
	
		    trackID = splitVals[0]; 
		    timepoint = parseInt(splitVals[1]);    
		    frame = timepoint - 1;  
		    
		    for (channel = 1; channel <= 2; channel++) {
		        if(channel == 1){
		        	ch_name = "CFP";
		        	} else {
		        		ch_name = "FRET";
		        		}
		        
		        selectWindow("stack");
		        Stack.setPosition(channel, 1, timepoint);
		        
		        run("Set Measurements...", "mean redirect=[stack]");
		        roiManager("select", i);
		        run("Measure");
		        updateResults();
		        setResult("Track", row, stackName + "_" + trackID);
		        updateResults();
		        setResult("Frame", row, frame);
		        updateResults();
		        setResult("Channel", row, ch_name);
		        updateResults();
				setResult("ROI", row, stackName + "_" + roiName);
		        updateResults();
		        
		        row++;
		        
		    }
		}
	
		
		saveAs("Results", saveFolder + "/Results_ " + stackName + ".csv");
	}
	
	newImage("ROI_Outlines", "RGB black", getWidth(), getHeight(), nFrames);

	// Draw outlines and labels
	for (i = 0; i < roiCount; i++) {
	    roiName = call("ij.plugin.frame.RoiManager.getName", i);  
	    roiName = replace(roiName, "Track_", "");
	    splitVals = split(roiName, "\\.");
	    if (lengthOf(splitVals) != 2) {
	        print("Error. ROI name not recognized:" + roiName);
	        continue;
	    }
	
	    trackID = splitVals[0];
	    timepoint = parseInt(splitVals[1]);
	    setSlice(timepoint);
	
	    roiManager("select", i);
	    roiManager("Set Fill Color", "green");
	    roiManager("draw");
	    
	    roiManager("select", i);
	    Roi.getBounds(x, y, width, height);
	    labelX = x  + 10;
	    labelY = y + 10;
	    setColor("cyan");
	    setFont("SansSerif", 10, "bold");
	    drawString(trackID, x, y);
	    
	}
	
	
	
	saveAs("Tiff", saveFolder + "/ROI_Outlines.tif");
	close();	
	print("\n \n___ \nExtracted mean intensities for each ROI and channel.");
		print("\n \n___ \nGenerating annotated ROI images.");
	
	// Draw ROIs and labels into ratio images
	run("Bio-Formats Importer", 
    	    "open=[" + mainFile + "] autoscale color_mode=Default view=Hyperstack stack_order=XYCZT timepoints=1");
	rename("raw");
		
	selectWindow("raw");
	run("Duplicate...", "duplicate channels=1");
	rename("ch1");
	
	selectWindow("raw");
	run("Duplicate...", "duplicate channels=2");
	rename("ch2");

	close("raw");
	
	imageCalculator("Divide create 32-bit stack", "ch2", "ch1");
	rename("Ratio");

	close("ch1");
	close("ch2");

	selectWindow("Ratio");
	run("Enhance Local Contrast (CLAHE)", "blocksize=15 histogram=256 maximum=3 mask=*None* normalize");
	run("mpl-magma");
	run("8-bit");
	run("Apply LUT");
	run("RGB Color");
	
	open(saveFolder + "/ROI_Outlines.tif");
	rename("ROI_Outlines");
	
	imageCalculator("Add create stack", "Ratio", "ROI_Outlines");
	rename("Overlay");
	saveAs("tiff", saveFolder + "/MasksAndThermalRatio.tif");
	
	

	close("Ratio");
	print("\n \n___ \nGenerated overlay of annotated ROIs and magma-LUT FRET imaging data stack");
	setBatchMode(false);
}






// ====== Let the macro cook... ======
main();


