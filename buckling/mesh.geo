h = .05; //.02; // mesh size

//Corner points
Point(1) = {-2, 0, 0, h};
Point(2) = {-2, 1, 0, h};
Point(3) = {2, 1, 0, h};
Point(4) = {2, 0, 0, h};

//Boundary
Line(1) = {1,2};
Line(2) = {2,3};
Line(3) = {3,4};
Line(4) = {4,1};

//Surface
Line Loop(1) = {1:4};
Plane Surface(1) = {1};
Physical Surface(1) = {1};

//For bc
Physical Line(1) = {1,3};