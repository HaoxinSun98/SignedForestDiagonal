include("graph.jl")

using LinearAlgebra
using Random
using Statistics
using Laplacians
using SparseArrays
using DataFrames
using IterativeSolvers
using CSV





function FMDE(G,tau,L)
    d = [length(G.nbr[j]) for j = 1:G.n];
    InForest = [false for j = 1:G.n];
    Next = [-1 for j = 1:G.n];
    Rootindex = zeros(Int, G.n);         
    rftrace= zeros(G.n);
    QQ = zeros(G.n)
    fenmu = 0;
    ww = [1 for j = 1:G.n];
    for p = 1:tau
        InForest .= false;
        Next .= -1;
        Rootindex .= 0;
        ww .= 0;
        num = 0;  
        for i = 1:G.n
            w = 1;   
            u = i;
            dic = Dict();
            dic[u] = 1; 
            while !InForest[u];
                seed = rand();
                if seed <= 1 / (1 + d[u])
                    InForest[u] = true;
                    Next[u] = -1;   
                    Rootindex[u] = u;
                else
                    k = floor(Int, seed * (1 + d[u]));
                    uu = G.nbr[u][k];
                    if haskey(dic, uu ) 
                        www = dic[uu] * w * (-L[u,uu])
                        if  www == 1   
                            w = dic[uu];
                            uu = Next[uu]
                            while haskey(dic, uu)
                                uuu = Next[uu]
                                delete!(dic, uu)
                                uu = uuu 
                            end
                            uu = G.nbr[u][k];
                            Next[u] = uu ;
                            u = Next[u]
                        else   
                            num += 1; 
                            Next[u]  = -2
                            InForest[u] = true;
                            Rootindex[u] = 0;
                        end
                    else
                        w = -w * L[u,uu]  
                        dic[uu] = w ;     
                        Next[u] = uu ;
                        u = Next[u]
                    end 
                end
            end
            rootnow = Rootindex[u];
            u = i
            while !InForest[u]
                InForest[u] = true;
                Rootindex[u] = rootnow;             
                u = Next[u];
            end
        end
        fenmu += 2^num;
        for i = 1:G.n 
            if Rootindex[i] == i 
                QQ[i ] += 2^num ;
            end
        end

    end
    return QQ/fenmu
end


function FMDEplus(G,tau,L)
    d = [length(G.nbr[j]) for j = 1:G.n];
    InForest = [false for j = 1:G.n];
    Next = [-1 for j = 1:G.n];
    Rootindex = zeros(Int, G.n);         
    rftrace= zeros(G.n);
    QQ = zeros(G.n )
    fenmu = 0;
    for p = 1:tau
        InForest .= false;
        Next .= -1;
        Rootindex .= 0;
        num = 0; 
        for i = 1:G.n
            w = 1;  
            u = i;
            dic = Dict();
            dic[u] = 1; 
            while !InForest[u];
                seed = rand();
                if seed <= 1 / (1 + d[u])
                    InForest[u] = true;
                    Next[u] = -1; 
                    Rootindex[u] = u;
                else
                    k = floor(Int, seed * (1 + d[u]));
                    uu = G.nbr[u][k];
                    if haskey(dic, uu ) 
                        www = dic[uu] * w * (-L[u,uu])
                        if  www == 1  
                            w = dic[uu];
                            uu = Next[uu]
                            while haskey(dic, uu)
                                uuu = Next[uu]
                                delete!(dic, uu)
                                uu = uuu 
                            end
                            uu = G.nbr[u][k];
                            Next[u] = uu ;
                            u = Next[u]
                        else   
                            num += 1; 
                            Next[u]  = -2
                            InForest[u] = true;
                            Rootindex[u] = 0;
                        end
                    else
                        w = -w * L[u,uu]  
                        dic[uu] = w ;      
                        Next[u] = uu ;
                        u = Next[u]
                    end 
                end
            end
            rootnow = Rootindex[u];
            u = i
            while !InForest[u]
                InForest[u] = true;
                Rootindex[u] = rootnow;             
                u = Next[u];
            end
        end
        product = calculate_products(G.n, Next,Rootindex, L)
        fenmu += 2^num;
        for i = 1:G.n 
            if Rootindex[i] != 0
                j = Rootindex[i];
                ll = L[j,i];
                if ll != 0  && j != i 
                    iw = product[i];
                    QQ[i] += 2^num* iw* (-ll) ;
                end
            end
        end

    end
    QQ = QQ./fenmu;
    for i = 1:G.n 
        QQ[i] = QQ[i]/(1+d[i])
        QQ[i] += 1/(1+d[i])
    end
    return QQ
end


function calculate_products(n, next, Rootindex, L)
    products = fill(1, n)  

    function dfs(node)
        if next[node] == -1  
            return 1
        end
        if products[node] != 1  
            return products[node]
        end

        next_node = next[node]
        product = dfs(next_node) * (-L[node,next_node])
        products[node] = product
        return products[node]
    end

    for i = 1:n
        if next[i] != -1 && Rootindex[i]!= 0 && products[i] == 1  
            dfs(i)
        end
    end

    return products
end

 


function FMDEmul(G,tau,L)
    th = Threads.nthreads();
    d = [length(G.nbr[j]) for j = 1:G.n];      
    QQ =  zeros(th, G.n);
    fenmu = zeros(tau);
    Threads.@threads for p = 1:tau
        idnow = Threads.threadid()
        InForest  = [false for j = 1:G.n];
        Next  = [-1 for j = 1:G.n];
        Rootindex  = zeros(Int, G.n); 
        num = 0; 
        dic = Dict{Int32,Int32}();
        for i = 1:G.n
            w = 1;  
            u = i;
            empty!(dic);
            dic[u] = 1; 
            while !InForest[u];
                seed = rand();
                if seed <= 1 / (1 + d[u])
                    InForest[u] = true;
                    Next[u] = -1;  
                    Rootindex[u] = u;
                else
                    k = floor(Int, seed * (1 + d[u]));
                    uu = G.nbr[u][k];
                    if haskey(dic, uu ) 
                        www = dic[uu] * w * (-L[u,uu])
                        if  www == 1     
                            w = dic[uu];
                            uu = Next[uu]
                            while haskey(dic, uu)
                                uuu = Next[uu]
                                delete!(dic, uu)
                                uu = uuu 
                            end
                            uu = G.nbr[u][k];
                            Next[u] = uu ;
                            u = Next[u]
                        else   
                            num += 1; 
                            Next[u]  = -2
                            InForest[u] = true;
                            Rootindex[u] = 0;
                        end
                    else
                        w = -w * L[u,uu]  
                        dic[uu] = w ;      
                        Next[u] = uu ;
                        u = Next[u]
                    end 
                end
            end
            rootnow = Rootindex[u];
            u = i
            while !InForest[u]
                InForest[u] = true;
                Rootindex[u] = rootnow;             
                u = Next[u];
            end
        end

        fenmu[p] += 2^num;
        for i = 1:G.n 
            if Rootindex[i] == i 
                QQ[idnow, i ] += 2^num ;
            end
        end

    end
    QQ = vec(sum(QQ,dims = 1) / (sum(fenmu)));
    return QQ 
end


function FMDEplusmul(G,tau,L)
    th = Threads.nthreads();
    d = [length(G.nbr[j]) for j = 1:G.n];      
    QQ =  zeros(th, G.n);
    fenmu = zeros(tau);
    Threads.@threads for p = 1:tau  
        idnow = Threads.threadid()
        InForest  = [false for j = 1:G.n];
        Next  = [-1 for j = 1:G.n];
        Rootindex  = zeros(Int, G.n); 
        num = 0; 
        dic = Dict{Int32,Int32}();
        for i = 1:G.n
            w = 1;  
            u = i;
            empty!(dic)
            dic[u] = 1; 
            while !InForest[u];
                seed = rand();
                if seed <= 1 / (1 + d[u])
                    InForest[u] = true;
                    Next[u] = -1;  
                    Rootindex[u] = u;
                else
                    k = floor(Int, seed * (1 + d[u]));
                    uu = G.nbr[u][k];
                    if haskey(dic, uu ) 
                        www = dic[uu] * w * (-L[u,uu])
                        if  www == 1     
                            w = dic[uu];
                            uu = Next[uu]
                            while haskey(dic, uu)
                                uuu = Next[uu]
                                delete!(dic, uu)
                                uu = uuu 
                            end
                            uu = G.nbr[u][k];
                            Next[u] = uu ;
                            u = Next[u]
                        else   
                            num += 1; 
                            Next[u]  = -2
                            InForest[u] = true;
                            Rootindex[u] = 0;
                        end
                    else
                        w = -w * L[u,uu]  
                        dic[uu] = w ;     
                        Next[u] = uu ;
                        u = Next[u]
                    end 
                end
            end
            rootnow = Rootindex[u];
            u = i
            while !InForest[u]
                InForest[u] = true;
                Rootindex[u] = rootnow;             
                u = Next[u];
            end
        end
        product = calculate_products(G.n, Next,Rootindex, L)
        fenmu[p] += 2^num;
        for i = 1:G.n 
            if Rootindex[i] != 0
                j = Rootindex[i];
                ll = L[j,i];
                if ll != 0  && j != i 
                    iw = product[i];
                    QQ[idnow,i] += 2^num* iw* (-ll) ;
                end
            end
        end

    end
    QQ =  vec(sum(QQ,dims = 1) / (sum(fenmu)));
    for i = 1:G.n 
        QQ[i] = QQ[i]/(1+d[i])
        QQ[i] += 1/(1+d[i])
    end
    return QQ
end

