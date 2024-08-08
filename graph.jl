struct Graph
    n :: Int # |V|
    m :: Int # |E|
    u :: Array{Int, 1}
    v :: Array{Int, 1} # uv is an edge
    w :: Array{Int, 1}# sign of each edge
    nbrw :: Array{Array{Int, 1}, 1} # sign of each edge, in nbr order
    nbr :: Array{Array{Int, 1}, 1}
    directed :: Bool
    # weighted :: Bool
end

using SparseArrays

function get_graph(ffname, directed = false, dir = "data/")
    n = 0;
    Label = Dict{Int32, Int32}();
    Origin = Dict{Int32, Int32}();
    getID(x :: Int) = haskey(Label, x) ? Label[x] : Label[x] = n += 1
    fname = string(dir,ffname);
    fin = open(fname, "r");
    str = readline(fin);
    str = split(str);
    #n   = parse(Int, str[1])
    m   = parse(Int, str[1]);
    u = Int[];  
    v = Int[];
    zz = Int[];

    tot = 0
    for i = 1 : m
        str = readline(fin);
        str = split(str);
        x   = parse(Int, str[1]);
        y   = parse(Int, str[2]);
        z = parse(Int, str[3])
        if x!=y
            u1 = getID(x);
            v1 = getID(y);
            Origin[u1] = x;
            Origin[v1] = y;
            push!(u, u1);
            push!(v, v1);
            if z > 0 
                z = 1 
            else 
                z = -1;
            end
            push!(zz, z);
            tot += 1;
        end
    end
    nbr=[ [ ] for i in 1:n ];
    w = [ [ ] for i in 1:n ];
    for i=1:tot
        u1=u[i];
        v1=v[i];
        z1 = zz[i]
        if directed
            push!(nbr[u1],v1);
            push!(w[u1], z1)
        else
            push!(nbr[u1],v1);
            push!(nbr[v1],u1);
            push!(w[u1], z1)
            push!(w[v1], z1)

        end
    end

    close(fin)
    return Graph(n, tot, u, v, zz, w, nbr,directed)
end


function lapsp(G :: Graph)
	d = [length(G.nbr[j]) for j = 1:G.n];
	a=zeros(G.n);
	for i=1:G.n
		a[i]=i;
	end
	if G.directed
		uu=zeros(G.m+G.n);
		vv=zeros(G.m+G.n);
		ww=zeros(G.m+G.n);
		tot =1;
		for i = 1 :G.n
			for j = 1:length(G.nbr[i])
				uu[tot] = i;
				vv[tot] = G.nbr[i][j];
				ww[tot] = -G.nbrw[i][j];
				tot += 1;
			end
		end

		uu[G.m+1:G.m+G.n]=a;
		vv[G.m+1:G.m+G.n]=a;
		ww[G.m+1:G.m+G.n]=d;
	    return sparse(uu,vv,ww)
	else
		uu=zeros(2*G.m+G.n);
		vv=zeros(2*G.m+G.n);
		ww=zeros(2*G.m+G.n);
		tot =1;
		for i = 1 :G.n
			for j = 1:length(G.nbr[i])
				uu[tot] = i;
				vv[tot] = G.nbr[i][j];
				ww[tot] = -G.nbrw[i][j];
				tot += 1;
			end
		end
		uu[2*G.m+1:2*G.m+G.n]=a;
		vv[2*G.m+1:2*G.m+G.n]=a;
		ww[2*G.m+1:2*G.m+G.n]=d;
	    return sparse(uu,vv,ww)
	end
end

# function Bsp(G::Graph)
# 	B :: SparseMatrixCSC{Float64} = spzeros(G.m,G.n)
#     for i = 1 : G.m
#         B[i, G.u[i]] = 1
#         B[i, G.v[i]] = -1
#     end
#     return B
# end

