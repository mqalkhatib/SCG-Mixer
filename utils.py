import os
from scipy.io import loadmat
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import minmax_scale
from tqdm import tqdm
import spectral
import matplotlib.pyplot as plt
from operator import truediv


###########################################################################################
def loadData(name): ## customize data and return data label and class_name
    data_path = os.path.join(os.getcwd(),'HSI_Splits')
    if name == 'Tangdaowan':
        data = loadmat(os.path.join(data_path, 'QUH-Tangdaowan.mat'))['Tangdaowan']
        Tr_gt = loadmat(os.path.join(data_path, 'Tangdaowan_train.mat'))['Tangdaowan_train']
        Te_gt = loadmat(os.path.join(data_path, 'Tangdaowan_test.mat'))['Tangdaowan_test']
        class_name = ["Unassigned", "Rubber track",    "Flaggingv",    "Sandy",    "Asphalt",    "Boardwalk",    "Rocky shallows",    "Grassland",
    "Bulrush",    "Gravel road",    "Ligustrum vicaryi",    "Coniferous pine",    "Spiraea",    "Bare soil",    "Buxus sinica",    "Photinia serrulata",
    "Populus",    "Ulmus pumila L",    "Seawater"]

    elif name == 'Pingan':
        data = loadmat(os.path.join(data_path, 'QUH-Pingan.mat'))['Haigang']
        Tr_gt = loadmat(os.path.join(data_path, 'Pingan_train.mat'))['Pingan_train']
        Te_gt = loadmat(os.path.join(data_path, 'Pingan_test.mat'))['Pingan_test']
        class_name = ["Unassigned", "Ship", "Seawater", "Trees"," Concrete structure building", "Floating pier", "Brick houses",
                      "Steel houses"," Wharf construction land", "Car", "Road"]

    elif name == 'Houston':
        data = loadmat(os.path.join(data_path, 'Houston13_HSI.mat'))['data_HS_HR']
        Tr_gt = loadmat(os.path.join(data_path, 'Houston_TrainImage.mat'))['TrainImage']
        Te_gt = loadmat(os.path.join(data_path, 'Houston_TestImage.mat'))['TestImage']
        class_name = ['Unassigned','Healthy Grass','Stressed Grass','Synthetic Grass',
              'Tree','Soil','Water','Residential','Commercial','Road','Highway',
              'Railway','Parking Lot1','Parking Lot2','Tennis Court','Running Track']
        
    elif name == 'Qingyun':
        data = loadmat(os.path.join(data_path, 'QUH-Qingyun.mat'))['Chengqu']
        Tr_gt = loadmat(os.path.join(data_path, 'Qingyun_train.mat'))['Qingyun_train']
        Te_gt = loadmat(os.path.join(data_path, 'Qingyun_test.mat'))['Qingyun_test']
        class_name = ['Unassigned', "Trees", "Concrete building", "Car", "Ironhide building", "Plastic playground", "Asphalt road"]
    
    return data, Tr_gt, Te_gt, class_name


###########################################################################################
def get_img_indexes (class_map, removeZeroindexes = True):
    """
    Get indices of elements in the class map.
    
    Parameters:
    class_map (numpy array): The class map (2D array).
    removeZero (bool): If True, return indices of non-zero elements, 
                       otherwise return indices of all elements.
    
    Returns:
    tuple: (indices, labels)
           - indices: List of tuples representing the indices of the selected elements.
           - labels: Array of labels corresponding to the indices.
    """
    if removeZeroindexes:
        # Get indices of non-zero values
        indices = np.argwhere(class_map != 0)
    else:
        # Get indices of all elements (including zeros)
        indices = np.argwhere(class_map != None)
    
    # Flatten the class map to get the corresponding pixel values (labels)
    labels = class_map[indices[:, 0], indices[:, 1]]
    
    # Convert indices to a list of tuples for easier use
    indices = [tuple(idx) for idx in indices]
    
    return indices, np.array(labels.tolist()) - 1

def createImageCubes(X, indices, windowSize):
    """
    Extract patches centered at given indices from the hyperspectral image 
    after applying zero padding.
    
    Parameters:
    X (numpy array): Hyperspectral image of shape (N, M, P)
    indices (list of tuples): List of indices where patches should be extracted
    windowSize (int): Window size, the patch will be of size (windowSize, windowSize)
    
    Returns:
    list: List of image patches extracted from the padded hyperspectral image
    """
    # Calculate margin based on window size
    margin = windowSize // 2
    
    # Apply zero padding to the hyperspectral image
    N, M, P = X.shape
    X_padded = np.zeros((N + 2 * margin, M + 2 * margin, P))
    
    # Offsets to place the original image in the center of the padded image
    x_offset = margin
    y_offset = margin
    X_padded[x_offset:N + x_offset, y_offset:M + y_offset, :] = X
    
    # Extract patches centered at the provided indices
    patches = []
    
    for idx in indices:
        i, j = idx
        i = i + margin
        j = j + margin
        # Get patch boundaries, ensuring the patch is centered at (i, j)
        i_min = i - margin  # Centered on the index, accounting for padding
        i_max = i_min + windowSize
        j_min = j - margin
        j_max = j_min + windowSize
        
        # Extract the patch
        patch = X_padded[i_min:i_max, j_min:j_max, :]
        

        patches.append(patch)
    
    return np.array(patches)

###########################################################################################
def splitTrainTestSet(X, y, testRatio):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testRatio, 
                                                        stratify=y)
    return X_train, X_test, y_train, y_test

###########################################################################################    
def applyPCA(X, numComponents=15, normalization = True):
    """PCA and processing
    Args:
        X (ndarray M*N*C): data needs DR
        numComponents (int, optional):  number of reserved components(Defaults to 15, 0 for no PCA).
        norm: normalization or not
    Returns:
        newX: processed data
        pca:
    """

    if numComponents == 0:
        newX = np.reshape(X, (-1, X.shape[2]))
    else:
        newX = np.reshape(X, (-1, X.shape[2]))
        pca = PCA(n_components=numComponents)   ##PCA and normalization
        newX = pca.fit_transform(newX)
    if normalization:
        newX = minmax_scale(newX, axis=1)
    newX = np.reshape(newX, (X.shape[0],X.shape[1], -1))
    return newX

###########################################################################################


def predict_by_batching(model, input_tensor_idx, batch_size, X, windowSize):
    '''
    Function to to perform predictions by dividing large tensor into small ones 
    to reduce load on GPU
    
    Parameters
    ----------
    model: The model itself with pre-trained weights.
    input_tensor: Tensor of diemnsion batches x windowSize x windowSize x channels x 1.
    batch_size: integer value smaller than batches .

    Returns
    -------
    Predicetd labels
    '''
    
    num_samples = len(input_tensor_idx)
    k = 0
    predictions = []
    for i in tqdm(range(0, num_samples, batch_size), desc="Progress"):
        k+=1
        
        batch = createImageCubes(X, input_tensor_idx[i:i + batch_size], windowSize)
        batch_predictions = model.predict(batch, verbose=0)
        predictions.append(batch_predictions)
        
    Y_pred_test = np.concatenate(predictions, axis=0)
  
    return Y_pred_test

###########################################################################################
def get_class_map(model, X, label, window_size):
    indexes, labels = get_img_indexes(label, removeZeroindexes = False)
    
    y_pred = predict_by_batching(model, indexes, 10000, X, window_size)
    
    y_pred = (np.argmax(y_pred, axis=1)).astype(np.uint8)
    
    Y_pred = np.reshape(y_pred, label.shape) + 1
    
   
    return Y_pred

###########################################################################################
import matplotlib.patches as mpatches
def img_display(data = None, rgb_band = None, classes = None,class_name = None,title = None, 
                figsize = (7,7),palette = spectral.spy_colors, Location = 'upper left'):
    if data is not None:
        im_rgb = np.zeros_like(data[:,:,0:3])
        im_rgb = data[:,:,rgb_band]
        im_rgb = im_rgb/(np.max(np.max(im_rgb,axis = 1),axis = 0))*255
        im_rgb = np.asarray(im_rgb,np.uint8)
        fig, rgbax = plt.subplots(figsize = figsize)
        rgbax.imshow(im_rgb)
        rgbax.set_title(title)
        rgbax.axis('off')
        
    elif classes is not None:
        rgb_class = np.zeros((classes.shape[0],classes.shape[1],3))
        for i in np.unique(classes):
            rgb_class[classes==i]=palette[i]
        rgb_class = np.asarray(rgb_class, np.uint8)
        _,classax = plt.subplots(figsize = figsize)
        classax.imshow(rgb_class)
        classax.set_title(title)
        classax.axis('off')
        
    if class_name is not None:
        # Create legend patches
        patches = []
        for i in np.unique(classes):
            color = np.array(palette[i]) / 255.0  # normalize RGB
            patches.append(mpatches.Patch(color=color, label=class_name[i]))

        # Add legend next to image
        classax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc= Location, borderaxespad=0., 
                       fontsize=15, title="Classes")
        #classax.legend(handles=patches, bbox_to_anchor=(0.5, -0.05), loc=Location, borderaxespad=0.,
        #               fontsize=15, title="Classes", ncol=4)

    plt.tight_layout()
        


def display_history(history):
    # Retrieve loss and accuracy data
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    epochs = range(1, len(loss) + 1)
    
    # Create a figure with 2 horizontal subplots
    plt.figure(figsize=(12, 5))
    
    # Subplot for training and validation loss
    plt.subplot(1, 2, 1)  # 1 row, 2 columns, first subplot
    plt.plot(epochs, loss, 'y', label='Training loss')
    plt.plot(epochs, val_loss, 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Subplot for training and validation accuracy
    plt.subplot(1, 2, 2)  # 1 row, 2 columns, second subplot
    plt.plot(epochs, acc, 'y', label='Training accuracy')
    plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    # Show the combined figure
    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.show()
    
    
    # Get training history
    val_acc = history.history['val_accuracy']
    best_epoch = np.argmax(val_acc)
    best_val = val_acc[best_epoch]
    
    # Plot Accuracy
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['accuracy'], 'y', label='Train Acc')
    plt.plot(val_acc, 'r', label='Val Acc')
    
    # Mark best epoch
    plt.axvline(best_epoch, color='k', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    plt.scatter(best_epoch, best_val, color='black')
    plt.text(best_epoch, best_val, f"{best_val:.2f}", fontsize=10, color='black', va='bottom')
    
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
        

def AA_andEachClassAccuracy(confusion_matrix):
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc



from collections import deque
def extract_connected_regions_per_class(
    class_map,
    pixels_per_class,
    regions_per_class=1,
    seed=None,
    ignore_labels=(0,),
    connectivity=8,
    region_gap=1,
    strict=False,
):
    """
    Extract multiple connected regions per class.

    The total pixel budget for each class is divided approximately equally
    among the requested regions.

    Parameters
    ----------
    class_map : np.ndarray
        Two-dimensional array of shape (H, W) containing class labels.

    pixels_per_class : int
        Total number of pixels to extract from each class.

    regions_per_class : int, default=1
        Number of connected regions to extract from each class.

    seed : int or None
        Random seed for reproducibility.

    ignore_labels : tuple
        Labels to ignore, such as the background label.

    connectivity : int
        Either 4 or 8.

    region_gap : int, default=1
        Minimum gap between selected regions, measured according to the
        selected connectivity.

        region_gap=0:
            Regions cannot overlap, but they may touch.

        region_gap=1:
            At least one layer of unselected pixels separates regions.

    strict : bool, default=False
        If True, raise an error when the requested number of regions or
        pixels cannot be extracted while maintaining connectivity and the
        requested gap.

        If False, return as many connected pixels and regions as possible.

    Returns
    -------
    region_map : np.ndarray
        Same shape as class_map. Selected pixels retain their original
        class labels, while all other pixels are set to zero.

    info : dict
        Metadata for every class and every selected region.
    """

    class_map = np.asarray(class_map)

    if class_map.ndim != 2:
        raise ValueError("class_map must be a two-dimensional array.")

    if not isinstance(pixels_per_class, (int, np.integer)):
        raise TypeError("pixels_per_class must be an integer.")

    if not isinstance(regions_per_class, (int, np.integer)):
        raise TypeError("regions_per_class must be an integer.")

    if pixels_per_class <= 0:
        raise ValueError("pixels_per_class must be greater than zero.")

    if regions_per_class <= 0:
        raise ValueError("regions_per_class must be greater than zero.")

    if pixels_per_class < regions_per_class:
        raise ValueError(
            "pixels_per_class must be at least as large as "
            "regions_per_class so that every region can contain a pixel."
        )

    if region_gap < 0:
        raise ValueError("region_gap cannot be negative.")

    if connectivity == 4:
        neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
        ]
    elif connectivity == 8:
        neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ]
    else:
        raise ValueError("connectivity must be either 4 or 8.")

    rng = np.random.default_rng(seed)
    height, width = class_map.shape

    region_map = np.zeros_like(class_map)
    info = {}

    def find_connected_components(mask):
        """Return all connected components of a Boolean mask."""

        visited = np.zeros_like(mask, dtype=bool)
        components = []

        for start_r, start_c in np.argwhere(mask):
            start_r = int(start_r)
            start_c = int(start_c)

            if visited[start_r, start_c]:
                continue

            component = []
            queue = deque([(start_r, start_c)])
            visited[start_r, start_c] = True

            while queue:
                r, c = queue.popleft()
                component.append((r, c))

                for dr, dc in neighbors:
                    nr = r + dr
                    nc = c + dc

                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and mask[nr, nc]
                        and not visited[nr, nc]
                    ):
                        visited[nr, nc] = True
                        queue.append((nr, nc))

            components.append(component)

        return components

    def grow_connected_region(component, target_size):
        """
        Grow a connected region of target_size pixels within one component.
        """

        component_mask = np.zeros((height, width), dtype=bool)

        for r, c in component:
            component_mask[r, c] = True

        seed_index = int(rng.integers(len(component)))
        seed_r, seed_c = component[seed_index]

        visited = np.zeros((height, width), dtype=bool)
        queue = deque([(seed_r, seed_c)])
        visited[seed_r, seed_c] = True

        selected = []

        while queue and len(selected) < target_size:
            r, c = queue.popleft()
            selected.append((r, c))

            local_neighbors = neighbors.copy()
            rng.shuffle(local_neighbors)

            for dr, dc in local_neighbors:
                nr = r + dr
                nc = c + dc

                if (
                    0 <= nr < height
                    and 0 <= nc < width
                    and component_mask[nr, nc]
                    and not visited[nr, nc]
                ):
                    visited[nr, nc] = True
                    queue.append((nr, nc))

        return selected, (int(seed_r), int(seed_c))

    def expand_mask(mask, number_of_steps):
        """
        Expand a Boolean mask by a specified number of neighborhood layers.
        """

        expanded = mask.copy()
        frontier = mask.copy()

        for _ in range(number_of_steps):
            new_frontier = np.zeros_like(mask, dtype=bool)

            for r, c in np.argwhere(frontier):
                r = int(r)
                c = int(c)

                for dr, dc in neighbors:
                    nr = r + dr
                    nc = c + dc

                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and not expanded[nr, nc]
                    ):
                        new_frontier[nr, nc] = True

            expanded |= new_frontier
            frontier = new_frontier

        return expanded

    # Divide the total pixel budget as evenly as possible.
    base_size, remainder = divmod(
        pixels_per_class,
        regions_per_class,
    )

    target_region_sizes = [
        base_size + (1 if index < remainder else 0)
        for index in range(regions_per_class)
    ]

    classes = [
        cls
        for cls in np.unique(class_map)
        if cls not in ignore_labels
    ]

    for cls in classes:
        class_mask = class_map == cls
        available_class_pixels = int(np.count_nonzero(class_mask))

        class_key = cls.item() if isinstance(cls, np.generic) else cls

        if strict and available_class_pixels < pixels_per_class:
            raise RuntimeError(
                f"Class {class_key} contains only "
                f"{available_class_pixels} pixels, but "
                f"{pixels_per_class} were requested."
            )

        # Pixels unavailable to subsequent regions.
        forbidden_mask = np.zeros((height, width), dtype=bool)

        class_region_info = []
        selected_class_pixels = 0

        for region_index, target_size in enumerate(
            target_region_sizes,
            start=1,
        ):
            candidate_mask = class_mask & ~forbidden_mask

            components = find_connected_components(candidate_mask)

            if not components:
                break

            sufficiently_large = [
                component
                for component in components
                if len(component) >= target_size
            ]

            if sufficiently_large:
                component = sufficiently_large[
                    int(rng.integers(len(sufficiently_large)))
                ]

                actual_target_size = target_size

            else:
                # No remaining component is large enough. Use the largest
                # available component while preserving connectivity.
                component = max(components, key=len)
                actual_target_size = min(target_size, len(component))

            selected_coordinates, selected_seed = grow_connected_region(
                component,
                actual_target_size,
            )

            selected_region_mask = np.zeros(
                (height, width),
                dtype=bool,
            )

            for r, c in selected_coordinates:
                region_map[r, c] = cls
                selected_region_mask[r, c] = True

            # Prevent later regions from overlapping or touching this region.
            forbidden_mask |= expand_mask(
                selected_region_mask,
                region_gap,
            )

            selected_count = len(selected_coordinates)
            selected_class_pixels += selected_count

            class_region_info.append(
                {
                    "region_index": region_index,
                    "seed": selected_seed,
                    "target_pixels": target_size,
                    "num_pixels": selected_count,
                }
            )

        extracted_regions = len(class_region_info)

        if strict:
            if extracted_regions != regions_per_class:
                raise RuntimeError(
                    f"Could extract only {extracted_regions} regions "
                    f"for class {class_key}; "
                    f"{regions_per_class} were requested."
                )

            if selected_class_pixels != pixels_per_class:
                raise RuntimeError(
                    f"Could extract only {selected_class_pixels} pixels "
                    f"for class {class_key}; "
                    f"{pixels_per_class} were requested."
                )

        info[class_key] = {
            "available_class_pixels": available_class_pixels,
            "requested_pixels": pixels_per_class,
            "selected_pixels": selected_class_pixels,
            "requested_regions": regions_per_class,
            "selected_regions": extracted_regions,
            "target_region_sizes": target_region_sizes.copy(),
            "regions": class_region_info,
        }

    return region_map, info






import random
from sklearn.utils import shuffle
def getTrainTestSplit(X, y, pxls_num, SeeD = 123):
    X = np.array(X)
    if type(pxls_num) != list:
        pxls_num = [pxls_num]*len(np.unique(y))
        
    if len(np.unique(y)) != len(pxls_num):
        print("length of pixels list doen't match the number of classes in the dataset")
        return
    else:
        xTrain = []
        yTrain = []
    
        xTest  = []
        yTest  = []
        for i in range(len(np.unique(y))):
            if pxls_num[i] > len(y[y==i]):
                print("Number of training pixles is larger than class pixels")
            #    return
            else:
                random.seed(SeeD) #optional to reproduce the data
                samples = random.sample(range(len(y[y==i])), pxls_num[i])
                xTrain.extend(X[y==i][samples])
                
                yTrain.extend(y[y==i][samples])
        
             
                tmp1 = list(X[y==i])
               
                tmp3 = list(y[y==i])
                for ele in sorted(samples, reverse = True):
                    del tmp1[ele]
                    del tmp3[ele]

                xTest.extend(tmp1)
                yTest.extend(tmp3)

                
    xTrain, yTrain = shuffle(xTrain, yTrain, random_state=321)  
    xTest,  yTest = shuffle(xTest, yTest, random_state=345)
       
    return xTrain, yTrain, xTest, yTest
        

def build_image_from_indices(indices, labels, image_shape):
    """
    indices: (N, 2) array → [row, col]
    labels:  (N,) array
    image_shape: (H, W)
    """

    image = np.zeros(image_shape, dtype=np.uint8)
    
    indices = np.array(indices)
    labels = np.array(labels) + 1
   
    rows = indices[:, 0]
    cols = indices[:, 1]

    image[rows, cols] = labels

    return image


def predict_by_batching_SVM(model, input_tensor_idx, batch_size, X, windowSize):
    '''
    Function to to perform predictions by dividing large tensor into small ones 
    to reduce load on GPU
    
    Parameters
    ----------
    model: The model itself with pre-trained weights.
    input_tensor: Tensor of diemnsion batches x windowSize x windowSize x channels x 1.
    batch_size: integer value smaller than batches .

    Returns
    -------
    Predicetd labels
    '''
    
    num_samples = len(input_tensor_idx)
    k = 0
    predictions = []
    for i in tqdm(range(0, num_samples, batch_size), desc="Progress"):
        k+=1
        
        batch = createImageCubes(X, input_tensor_idx[i:i + batch_size], windowSize)
        batch =  np.reshape(batch,[np.shape(batch)[0], np.shape(batch)[1]*np.shape(batch)[2]*np.shape(batch)[3]] )

        batch_predictions = model.predict(batch)
        
        predictions.append(batch_predictions)
        
    Y_pred_test = np.concatenate(predictions, axis=0)
  
    return Y_pred_test



def get_patch_bounds(row, col, patch_size, H, W):
    margin = patch_size // 2

    r1 = max(row - margin, 0)
    r2 = min(row + margin + 1, H)

    c1 = max(col - margin, 0)
    c2 = min(col + margin + 1, W)

    return r1, r2, c1, c2

def calculate_same_class_leakage(train_image, test_image, patch_size):
    """
    Calculate same-class pixel-level leakage between training and testing patches.

    Parameters
    ----------
    train_image : 2D numpy array
        Label image containing training center pixels.
        Background/unlabelled pixels should be 0.

    test_image : 2D numpy array
        Label image containing testing center pixels.
        Background/unlabelled pixels should be 0.

    patch_size : int
        Patch size, e.g., 9, 11, 13.

    Returns
    -------
    leakage_percentage : float
        Total same-class overlapped pixels divided by the total number of
        pixels inside all testing patches, multiplied by 100.

    average_overlap_ratio : float
        Average overlap ratio among testing patches that have non-zero
        same-class overlap.

    total_same_class_overlap : int
        Total number of same-class overlapped pixels.

    total_test_patch_pixels : int
        Total number of pixels inside all testing patches.

    num_overlapped_test_patches : int
        Number of testing patches with non-zero same-class overlap.
    """

    train_image = np.asarray(train_image)
    test_image = np.asarray(test_image)

    if train_image.shape != test_image.shape:
        raise ValueError("train_image and test_image must have the same shape.")

    H, W = train_image.shape

    train_centers = np.argwhere(train_image > 0)
    test_centers = np.argwhere(test_image > 0)

    class_labels = np.unique(train_image)
    class_labels = class_labels[class_labels > 0]

    # Create one training coverage map for each class.
    # Each map indicates which pixels are covered by training patches of that class.
    train_coverage_by_class = {}

    for cls in class_labels:
        train_coverage_by_class[cls] = np.zeros((H, W), dtype=bool)

    # Mark the pixels covered by each training patch in the corresponding class map.
    for row, col in train_centers:
        cls = train_image[row, col]

        r1, r2, c1, c2 = get_patch_bounds(row, col, patch_size, H, W)

        train_coverage_by_class[cls][r1:r2, c1:c2] = True

    total_same_class_overlap = 0
    total_test_patch_pixels = 0

    overlap_ratios = []

    # Check each testing patch against the training coverage map of the same class.
    for row, col in test_centers:
        test_cls = test_image[row, col]

        r1, r2, c1, c2 = get_patch_bounds(row, col, patch_size, H, W)

        test_patch_pixels = (r2 - r1) * (c2 - c1)

        if test_cls in train_coverage_by_class:
            same_class_overlap = np.sum(
                train_coverage_by_class[test_cls][r1:r2, c1:c2]
            )
        else:
            same_class_overlap = 0

        total_same_class_overlap += same_class_overlap
        total_test_patch_pixels += test_patch_pixels

        # Compute overlap ratio for this testing patch.
        # Only non-zero overlap cases are included in the average.
        if same_class_overlap > 0:
            overlap_ratio = same_class_overlap / test_patch_pixels
            overlap_ratios.append(overlap_ratio)

    leakage_percentage = (
        total_same_class_overlap / total_test_patch_pixels
    ) * 100 if total_test_patch_pixels > 0 else 0.0

    average_overlap_ratio = (
        np.mean(overlap_ratios) * 100
    ) if len(overlap_ratios) > 0 else 0.0

    num_overlapped_test_patches = len(overlap_ratios)

    return leakage_percentage, average_overlap_ratio
       


import matplotlib.patches as mpatches
def img_display2(data=None, rgb_band=None, classes=None, class_name=None, title=None, 
                figsize=(7, 7), palette=spectral.spy_colors, Location='upper left',
                unassigned_value=0):

    if data is not None:
        im_rgb = np.zeros_like(data[:, :, 0:3])
        im_rgb = data[:, :, rgb_band]
        im_rgb = im_rgb / (np.max(np.max(im_rgb, axis=1), axis=0)) * 255
        im_rgb = np.asarray(im_rgb, np.uint8)

        fig, rgbax = plt.subplots(figsize=figsize)
        rgbax.imshow(im_rgb)
        rgbax.set_title(title)
        rgbax.axis('off')
        
    elif classes is not None:
        rgb_class = np.zeros((classes.shape[0], classes.shape[1], 3))

        for i in np.unique(classes):
            if i == unassigned_value:
                rgb_class[classes == i] = [255, 255, 255]   # white
            else:
                rgb_class[classes == i] = palette[i]

        rgb_class = np.asarray(rgb_class, np.uint8)

        _, classax = plt.subplots(figsize=figsize)
        classax.imshow(rgb_class)
        classax.set_title(title)
        classax.axis('off')
        
    if class_name is not None:
        patches = []

        for i in np.unique(classes):
            if i == unassigned_value:
                color = np.array([255, 255, 255]) / 255.0
            else:
                color = np.array(palette[i]) / 255.0

            patches.append(mpatches.Patch(color=color, label=class_name[i]))

        classax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc=Location,
                       borderaxespad=0., fontsize=15, title="Classes")

    plt.tight_layout()
    
def save_results_txt(Aa, Oa, K, Ea, class_name, filename, Test_time):
    """
    Save classification results and test times to a text file.

    Parameters
    ----------
    Aa : list
        Average Accuracy (%) for each run.
    Oa : list
        Overall Accuracy (%) for each run.
    K : list
        Kappa (%) for each run.
    Ea : list
        Per-class accuracies (%) for each run.
        Shape: (num_runs, num_classes)
    class_name : list or dict
        Class names indexed from 1.
    filename : str
        Output text-file path.
    Test_time : list
        Test/inference time (seconds) for each run.
    """

    # Convert to numpy arrays
    Aa = np.asarray(Aa, dtype=float)
    Oa = np.asarray(Oa, dtype=float)
    K = np.asarray(K, dtype=float)
    Ea = np.asarray(Ea, dtype=float)
    Test_time = np.asarray(Test_time, dtype=float)

    # Validate number of runs
    if not (
        len(Aa) == len(Oa) == len(K) == len(Ea) == len(Test_time)
    ):
        raise ValueError(
            "Aa, Oa, K, Ea, and Test_time must have "
            "the same number of runs."
        )

    # Overall statistics
    oa_mean = np.mean(Oa)
    oa_std = np.std(Oa)

    aa_mean = np.mean(Aa)
    aa_std = np.std(Aa)

    k_mean = np.mean(K)
    k_std = np.std(K)

    # Test time statistics
    time_mean = np.mean(Test_time)
    time_std = np.std(Test_time)

    # Per-class statistics
    ea_mean = np.mean(Ea, axis=0)
    ea_std = np.std(Ea, axis=0)

    # Create output directory if necessary
    directory = os.path.dirname(filename)

    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(filename, "w") as f:

        f.write("=" * 85 + "\n")
        f.write("EXPERIMENT RESULTS\n")
        f.write("=" * 85 + "\n\n")

        # ---------------------------------------------------------
        # Individual runs
        # ---------------------------------------------------------
        f.write("Individual Runs\n")
        f.write("-" * 85 + "\n")

        f.write(
            f"{'Run':<10}"
            f"{'OA (%)':<15}"
            f"{'AA (%)':<15}"
            f"{'Kappa (%)':<15}"
            f"{'Test Time (s)':<20}\n"
        )

        f.write("-" * 85 + "\n")

        for i in range(len(Oa)):
            f.write(
                f"{i+1:<10}"
                f"{Oa[i]:<15.2f}"
                f"{Aa[i]:<15.2f}"
                f"{K[i]:<15.2f}"
                f"{Test_time[i]:<20.4f}\n"
            )

        # ---------------------------------------------------------
        # Overall summary
        # ---------------------------------------------------------
        f.write("\n")
        f.write("=" * 85 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 85 + "\n")

        f.write(f"OA          = {oa_mean:.2f} +/- {oa_std:.2f}\n")
        f.write(f"AA          = {aa_mean:.2f} +/- {aa_std:.2f}\n")
        f.write(f"Kappa       = {k_mean:.2f} +/- {k_std:.2f}\n")
        f.write(
            f"Test Time   = {time_mean:.4f} +/- "
            f"{time_std:.4f} seconds\n"
        )

        # ---------------------------------------------------------
        # Per-class accuracy
        # ---------------------------------------------------------
        f.write("\n")
        f.write("=" * 85 + "\n")
        f.write("PER-CLASS ACCURACY\n")
        f.write("=" * 85 + "\n")

        f.write(
            f"{'Class':<30}"
            f"{'Mean (%)':<15}"
            f"{'Std (%)':<15}"
            f"{'Mean +/- Std':<20}\n"
        )

        f.write("-" * 85 + "\n")

        for i in range(len(ea_mean)):

            try:
                name = class_name[i + 1]
            except (IndexError, KeyError):
                name = f"Class {i + 1}"

            f.write(
                f"{name:<30}"
                f"{ea_mean[i]:<15.2f}"
                f"{ea_std[i]:<15.2f}"
                f"{ea_mean[i]:.2f} +/- {ea_std[i]:.2f}\n"
            )

        f.write("\n")
        f.write("=" * 85 + "\n")
